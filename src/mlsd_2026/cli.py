import argparse
import math
from contextlib import nullcontext
from time import monotonic
from typing import get_args
from uuid import UUID, uuid4

from confluent_kafka import Consumer, KafkaException

from .diagnosis.models import DiagnosisRequest, DiagnosisResponse, Method
from .messaging.kafka import (
    REQUESTS,
    parse_response,
    producer,
    publish,
    response_consumer,
)


def wait_for_reply(
    consumer: Consumer, request: DiagnosisRequest, timeout: float
) -> DiagnosisResponse:
    key = str(request.request_id).encode()
    deadline = monotonic() + timeout
    while (remaining := deadline - monotonic()) > 0:
        msg = consumer.poll(min(remaining, 1))
        if msg is None:
            continue
        if msg.error():
            raise KafkaException(msg.error())
        if msg.key() == key:
            return parse_response(request, msg.value())
    raise TimeoutError("Response timeout")


def main():
    parser = argparse.ArgumentParser(description="Submit an incident to Kafka.")
    parser.add_argument("incident_id")
    parser.add_argument("--method", required=True, choices=get_args(Method))
    parser.add_argument("--request-id", type=UUID, default=uuid4())
    parser.add_argument("--wait", action="store_true", help="Print the matching report")
    parser.add_argument(
        "--timeout", type=float, default=150, help="Seconds to wait for a reply"
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    try:
        request = DiagnosisRequest(
            request_id=args.request_id, incident_id=args.incident_id, method=args.method
        )
    except ValueError:
        parser.error("Invalid incident ID")
    key = str(request.request_id)
    try:
        with response_consumer() if args.wait else nullcontext() as consumer:
            publish(producer(), REQUESTS, [(key.encode(), request.model_dump_json())])
            print(key, flush=True)
            if args.wait:
                reply = wait_for_reply(consumer, request, args.timeout)
                if reply.status == "failed":
                    parser.exit(1, f"{key} — {reply.error}\n")
                print(reply.result.markdown)
    except (TimeoutError, KafkaException, BufferError, RuntimeError, ValueError) as exc:
        reason = "Invalid response" if isinstance(exc, ValueError) else str(exc)
        parser.exit(1, f"{reason}. Retry with --request-id {key}\n")


if __name__ == "__main__":
    main()
