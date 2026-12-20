import logging
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from confluent_kafka import Consumer, KafkaException

from ..diagnosis.facade import DiagnosisFacade
from . import repository
from .kafka import BROKERS, REQUESTS, RESPONSES, producer, publish


class Worker:
    def __init__(self, facade: DiagnosisFacade):
        self.facade = facade
        self.workers = int(os.getenv("MAX_WORKERS", "4"))
        if self.workers < 1:
            raise ValueError("MAX_WORKERS must be positive")
        self.stop = Event()
        self.assigned = Event()
        self.output = producer()

    def ready(self) -> bool:
        if not self.assigned.is_set():
            return False
        try:
            topics = self.output.list_topics(timeout=1).topics
            return all(
                name in topics and not topics[name].error
                for name in (REQUESTS, RESPONSES)
            )
        except KafkaException:
            return False

    def run(self):
        while not self.stop.is_set():
            try:
                self.consume()
            except Exception:
                logging.exception("Uncommitted Kafka batch, reconnecting")
                self.stop.wait(2)

    def consume(self):
        consumer = Consumer(
            {
                "bootstrap.servers": BROKERS,
                "group.id": "incident-diagnosis",
                "enable.auto.commit": False,
                "auto.offset.reset": "earliest",
                "max.poll.interval.ms": 300000,
            }
        )
        try:
            consumer.subscribe(
                [REQUESTS],
                on_assign=lambda _, parts: (
                    self.assigned.set() if parts else self.assigned.clear()
                ),
                on_revoke=lambda *_: self.assigned.clear(),
            )
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                while not self.stop.is_set():
                    first = consumer.poll(0.25)
                    if first is None:
                        continue
                    messages = [first]
                    if self.workers > 1:
                        messages.extend(
                            consumer.consume(self.workers - 1, timeout=0.005)
                        )
                    for message in messages:
                        if message.error():
                            raise KafkaException(message.error())
                    replies = list(pool.map(self.process, messages))
                    publish(
                        self.output,
                        RESPONSES,
                        (
                            (msg.key(), reply.payload())
                            for msg, reply in zip(messages, replies)
                        ),
                    )
                    repository.published(replies)
                    for partition in consumer.commit(asynchronous=False):
                        if partition.error:
                            raise KafkaException(partition.error)
        finally:
            self.assigned.clear()
            consumer.close()

    def process(self, message):
        return self.facade.handle(message.key(), message.value())
