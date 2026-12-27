import os
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager

from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition

from ..diagnosis.models import DiagnosisRequest, DiagnosisResponse

BROKERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "127.0.0.1:9092")
REQUESTS = "diagnosis.requests"
RESPONSES = "diagnosis.responses"


def producer() -> Producer:
    return Producer(
        {
            "bootstrap.servers": BROKERS,
            "enable.idempotence": True,
            "linger.ms": 0,
            "message.timeout.ms": 15000,
        }
    )


def publish(client: Producer, topic: str, records: Iterable[tuple[bytes | None, str]]):
    errors = []

    def delivered(error, message):
        if error:
            errors.append(error)

    for key, payload in records:
        client.produce(topic, key=key, value=payload, on_delivery=delivered)
    if client.flush(20):
        raise TimeoutError("Kafka delivery timeout")
    if errors:
        raise KafkaException(errors[0])


@contextmanager
def response_consumer() -> Iterator[Consumer]:
    """Capture explicit end offsets before sending, even for an instant replay."""
    config = {
        "bootstrap.servers": BROKERS,
        "group.id": "diagnosis-reader",
        "enable.auto.commit": False,
        "auto.offset.reset": "error",
    }
    with closing(Consumer(config)) as consumer:
        topics = consumer.list_topics(RESPONSES, timeout=10).topics
        partitions = topics[RESPONSES].partitions
        if not partitions:
            raise RuntimeError(f"No partitions for {RESPONSES}")
        offsets = []
        for index in partitions:
            partition = TopicPartition(RESPONSES, index)
            _, end = consumer.get_watermark_offsets(partition, timeout=10)
            offsets.append(TopicPartition(RESPONSES, index, end))
        consumer.assign(offsets)
        yield consumer


def parse_response(
    request: DiagnosisRequest, payload: bytes | None
) -> DiagnosisResponse:
    reply = DiagnosisResponse.model_validate_json(payload or b"")
    report = reply.result
    if (
        reply.request_id != request.request_id
        or (
            report
            and (report.id != request.incident_id or report.method != request.method)
        )
        or (reply.status == "completed" and (not report or reply.error))
        or (reply.status == "failed" and not reply.error)
    ):
        raise ValueError("Unexpected response")
    return reply
