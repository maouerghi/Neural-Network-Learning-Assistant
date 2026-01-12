---
topic: rag_chunking
language: python
level: advanced
use_case: retrieval
---

# Stack Trace Chunking Guidelines

## Chunk Units
- Exception type
- Error message
- Failing line
- Function name

## Recommended Chunk Size
- 150–300 tokens per error entry

## Embedding Strategy
- Embed stack traces as raw text
- Embed fixes separately
- Link via metadata: `error_type`, `module`, `severity`