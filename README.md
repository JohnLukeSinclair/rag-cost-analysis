# RAG Cost Analysis

## Overview

This project investigates whether Retrieval Augmented Generation (RAG) can reduce Large Language Model (LLM) API costs when extracting structured information from documents.

The experiment compares full document processing with selective context retrieval using vector embeddings and cosine similarity.

## Research Objective

Evaluate whether selective context retrieval reduces token consumption and API costs while preserving information extraction accuracy.

## Technologies

- Python
- OpenAI API
- NumPy
- Vector embeddings
- Cosine similarity

## Methodology

1. Divide a synthetic document into overlapping sentence blocks.
2. Generate vector embeddings for each block.
3. Generate a vector embedding for the query.
4. Rank document blocks using cosine similarity.
5. Retrieve the two most relevant blocks.
6. Compare full document processing with retrieved context processing.
7. Calculate token consumption, estimated API costs and the break even point.

## Experimental Results

| Metric | Full Text | Initial RAG | Recurring RAG |
|---|---:|---:|---:|
| LLM input tokens | 396 | 166 | 166 |
| LLM output tokens | 16 | 16 | 16 |
| Estimated API cost (USD) | 0.00004760 | 0.00003364 | 0.00002476 |
| Cost reduction | 0% | 29.33% | 47.98% |

![RAG Cost Comparison](images/cost_comparison.png)

*Estimated API costs based on a single test query.
Recurring RAG costs assume reuse of document embeddings.*

## Key Findings

- 58.08% reduction in LLM input tokens.
- 29.33% estimated initial cost reduction, including document embeddings.
- 47.98% projected recurring cost reduction when document embeddings are reused.
- Estimated break even point of one query.
- Both approaches returned the same correct JSON response.

## Limitations

This experiment uses a small synthetic document and a single query. The results cannot yet be generalised to larger datasets or more complex queries.

Recurring costs assume that document embeddings are stored and reused. Persistent embedding storage is not yet implemented.

API costs are estimates calculated using the pricing assumptions defined in the source code.

## Installation

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Configure your OPENAI_API_KEY environment variable using your own API credentials.

Run the experiment:

```bash
python experiment.py
```

## Future Development

- Evaluate larger documents and multiple queries.
- Implement persistent embedding storage.
- Compare different chunk sizes and overlap configurations.
- Evaluate different retrieval thresholds.
- Benchmark response latency and extraction accuracy.
- Investigate the impact of prompt caching on cost efficiency.

## Author

John Sinclair

BEng Computer Engineering student, University of Pretoria.

[LinkedIn](https://www.linkedin.com/in/johnsinclairengineering/)
