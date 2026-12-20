import argparse
from typing import get_args
from uuid import UUID, uuid4

from .diagnosis.models import DiagnosisRequest, Method
from .messaging.kafka import REQUESTS, producer, publish


def main():
    parser = argparse.ArgumentParser(description="Submit an incident to Kafka.")
    parser.add_argument("incident_id")
    parser.add_argument("--method", required=True, choices=get_args(Method))
    parser.add_argument("--request-id", type=UUID, default=uuid4())
    args = parser.parse_args()
    try:
        request = DiagnosisRequest(**vars(args))
    except ValueError:
        parser.error("Invalid incident ID")
    key = str(request.request_id)
    publish(producer(), REQUESTS, [(key.encode(), request.model_dump_json())])
    print(key)


if __name__ == "__main__":
    main()
