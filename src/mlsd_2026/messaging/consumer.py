import logging
import os
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from threading import Event

from confluent_kafka import Consumer, KafkaException, TopicPartition

from ..diagnosis.facade import DiagnosisFacade, parse_key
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
                logging.exception("Uncommitted Kafka requests, reconnecting")
                self.stop.wait(2)

    def consume(self):
        consumer = Consumer(
            {
                "bootstrap.servers": BROKERS,
                "group.id": "incident-diagnosis",
                "enable.auto.commit": False,
                "enable.auto.offset.store": False,
                "auto.offset.reset": "earliest",
                "max.poll.interval.ms": 300000,
            }
        )
        revoked = Event()

        def revoke(*_):
            self.assigned.clear()
            revoked.set()

        try:
            consumer.subscribe(
                [REQUESTS],
                on_assign=lambda _, parts: (
                    self.assigned.set() if parts else self.assigned.clear()
                ),
                on_revoke=revoke,
            )
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                self.process(consumer, pool, revoked)
        finally:
            self.assigned.clear()
            consumer.close()

    def process(self, consumer, pool, revoked: Event):
        # Only the head of each UUID queue is eligible to run.
        queues = defaultdict(deque)
        running = {}
        next_offsets = {}

        def start(key):
            msg = queues[key][0]
            running[pool.submit(self.facade.handle, msg.key(), msg.value())] = key

        while running or not self.stop.is_set():
            free = self.workers - sum(map(len, queues.values()))
            if free and not self.stop.is_set():
                messages = [] if running else consumer.consume(1, timeout=0.25)
                if (running or messages) and len(messages) < free:
                    messages.extend(
                        consumer.consume(free - len(messages), timeout=0.005)
                    )
                if revoked.is_set():
                    # Let the new owner replay any uncommitted work.
                    return
                for msg in messages:
                    if msg.error():
                        raise KafkaException(msg.error())
                    next_offsets[msg.partition()] = msg.offset() + 1
                    key = parse_key(msg.key())
                    queues[key].append(msg)
                    if len(queues[key]) == 1:
                        start(key)
                free -= len(messages)

            if not running:
                continue
            timeout = 0 if free and not self.stop.is_set() else None
            done, _ = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
            if not done:
                continue
            replies = {running.pop(task): task.result() for task in done}
            publish(
                self.output,
                RESPONSES,
                (
                    (queues[key][0].key(), reply.payload())
                    for key, reply in replies.items()
                ),
            )
            repository.published(list(replies.values()))
            for key in replies:
                queues[key].popleft()
                if queues[key]:
                    start(key)
                else:
                    del queues[key]

            # Never commit past a slower, unpublished message in the same partition.
            safe = next_offsets.copy()
            for queue in queues.values():
                for msg in queue:
                    part = msg.partition()
                    safe[part] = min(safe[part], msg.offset())
            offsets = [TopicPartition(REQUESTS, p, n) for p, n in safe.items()]
            for partition in consumer.commit(offsets=offsets, asynchronous=False):
                if partition.error:
                    raise KafkaException(partition.error)
            for part, offset in safe.items():
                if offset == next_offsets[part]:
                    del next_offsets[part]
