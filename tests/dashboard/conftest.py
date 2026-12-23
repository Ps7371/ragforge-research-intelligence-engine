"""Keep dashboard tests from writing to logs/dashboard.log (a NullHandler on the 'ragforge' logger stops the file handler being created)."""
import logging

from dashboard.services import rag_service

if not any(isinstance(h, logging.NullHandler) for h in rag_service.log.handlers):
    rag_service.log.addHandler(logging.NullHandler())
    rag_service.log.propagate = True  # let pytest's caplog still see records
