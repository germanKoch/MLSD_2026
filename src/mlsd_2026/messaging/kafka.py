import os
from collections.abc import Iterable

from confluent_kafka import KafkaException, Producer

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
