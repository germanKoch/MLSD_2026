"""Measure Kafka acknowledgement and end-to-end diagnosis latency."""

import argparse
import csv
import math
from collections import Counter
from contextlib import closing
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from confluent_kafka import Consumer, KafkaException, TopicPartition

from mlsd_2026.diagnosis.models import DiagnosisRequest, DiagnosisResponse
from mlsd_2026.messaging.kafka import BROKERS, REQUESTS, RESPONSES, producer


def follow_responses(consumer):
    partitions = (
        consumer.list_topics(RESPONSES, timeout=10).topics[RESPONSES].partitions
    )
    if not partitions:
        raise RuntimeError(f"No partitions for {RESPONSES}")
    offsets = []
    for index in partitions:
        partition = TopicPartition(RESPONSES, index)
        _, end = consumer.get_watermark_offsets(partition, timeout=10)
        offsets.append(TopicPartition(RESPONSES, index, end))
    consumer.assign(offsets)


def run(args, cases, writer, consumer):
    client = producer()
    client.list_topics(REQUESTS, timeout=10)
    follow_responses(consumer)
    pending = {}
    acks = {}
    counts = Counter()
    latencies = []
    cost = sent = 0

    def delivered(error, message):
        if error:
            raise KafkaException(error)
        acks[message.key()] = message.latency() * 1000

    origin = perf_counter()
    while sent < args.requests or pending:
        while sent < args.requests and len(pending) < args.concurrency:
            request = DiagnosisRequest(
                request_id=uuid4(),
                incident_id=cases[sent % len(cases)],
                method=args.method,
            )
            key = str(request.request_id).encode()
            pending[key] = (request, perf_counter())
            client.produce(
                REQUESTS,
                key=key,
                value=request.model_dump_json(),
                on_delivery=delivered,
            )
            sent += 1
        if len(acks) < len(pending):
            client.poll(0.001)
        if perf_counter() - next(iter(pending.values()))[1] > 150:
            raise TimeoutError(f"Missing replies for {len(pending)} requests")
        message = consumer.poll(0.1 if len(acks) == len(pending) else 0)
        if message is None:
            continue
        if message.error():
            raise KafkaException(message.error())
        key = message.key()
        if key not in pending:
            continue
        request, start = pending.pop(key)
        reply = DiagnosisResponse.model_validate_json(message.value())
        report = reply.result
        if reply.request_id != request.request_id or (
            report
            and (report.id != request.incident_id or report.method != request.method)
        ):
            raise ValueError("Unexpected response")
        finish = perf_counter()
        if key not in acks:
            client.flush(20)
        latency = (finish - start) * 1000
        status = reply.error or report.prediction.status
        counts[status] += 1
        if reply.status == "completed":
            latencies.append(latency)
        cost += report.cost_usd if report else 0
        writer.writerow(
            [
                args.method,
                args.concurrency,
                request.incident_id,
                request.request_id,
                report.run if report else None,
                round(start - origin, 6),
                round(finish - origin, 6),
                round(acks.pop(key), 4),
                round(latency, 4),
                report.elapsed_s if report else None,
                status,
                report.cost_usd if report else None,
                report.unconfirmed_usd if report else None,
            ]
        )

    duration = finish - origin
    print(dict(counts))
    print(f"{duration:.6f} s, {len(latencies) / duration:.3f} completed/s, ${cost:.9f}")
    latencies.sort()
    if latencies:
        for p in (50, 95, 99):
            rank = math.ceil(p * len(latencies) / 100)
            print(f"p{p} = {latencies[rank - 1]:.4f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["B1", "B2", "agent"], default="B1")
    parser.add_argument("--cases", type=Path, default=Path("runs/prepared/cases"))
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True, help="New CSV file")
    args = parser.parse_args()
    cases = sorted(path.stem for path in args.cases.glob("*.json"))
    if not cases:
        parser.error(f"No prepared cases in {args.cases}")
    if not 1 <= args.concurrency <= args.requests:
        parser.error("Expected 1 <= concurrency <= requests")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "bootstrap.servers": BROKERS,
        "group.id": "diagnosis-load",
        "enable.auto.commit": False,
    }
    with (
        args.out.open("x", newline="") as stream,
        closing(Consumer(config)) as consumer,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            "method concurrency id request_id run start_s finish_s ack_ms latency_ms elapsed_s status cost_usd unconfirmed_usd".split()
        )
        run(args, cases, writer, consumer)
