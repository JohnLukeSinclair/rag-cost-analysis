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

## Phase 2: Query Decomposition

### Research Objective

Investigate whether decomposing compound queries into individual
information requirements improves information extraction accuracy,
and evaluate the associated computational costs.

### Implemented Architectures

| Architecture | Description |
|---|---|
| Normal | Full document processing |
| RAG01 | Conventional retrieval using the original query |
| RAG02 | Independent subquery decomposition and retrieval |

### RAG02 Architecture

RAG02 decomposes a compound query into independent information
requirements, retrieves relevant context for each subquery using
vector embeddings and cosine similarity, and consolidates the
retrieved context for final LLM processing.

![RAG02 Architecture](images/rag02_architecture.png)

### Experimental Results

The following results represent selected direct and independent
query benchmarks.

| Query Type | Architecture | Accuracy | Total Cost Reduction | Execution Cost Reduction |
|---|---|---:|---:|---:|
| Direct | Normal | 100% | 0% | 0% |
| Direct | RAG01 | 100% | N/A | 93.11% |
| Direct | RAG02 | 100% | N/A | 89.17% |
| Independent | Normal | 100% | 0% | 0% |
| Independent | RAG01 | 33.33% | 67.44% | 97.04% |
| Independent | RAG02 | 100% | 47.08% | 76.68% |

![Experimental Results](images/query_decomposition_results.png)

Total cost includes document initialisation and query execution.
Execution cost assumes that document embeddings are already available.
All cost reductions are relative to full document processing.

[Benchmark results CSV](results/query_decomposition_results.csv)

### Key Findings

- Conventional RAG achieved full accuracy at a lower execution
  cost than RAG02 for the selected direct query.
- Query decomposition improved accuracy from 33.33% to 100%
  for the selected independent compound query.
- Query decomposition introduces additional computational overhead.
- Decomposition does not consistently improve extraction accuracy.
- Query structure should inform retrieval strategy selection.

### Proposed Architecture: Sequential Query Decomposition

Sequential decomposition addresses dependent information
requirements by using intermediate answers to formulate
subsequent retrieval queries.

![Sequential Decomposition](images/sequential_architecture.png)

Status: Proposed. Implementation and validation pending.

### Proposed Architecture: Adaptive RAG

The proposed adaptive architecture classifies queries according
to their information requirements and dependencies before
selecting an appropriate retrieval strategy.

| Query Classification | Retrieval Strategy |
|---|---|
| Direct | Conventional RAG |
| Independent | Parallel query decomposition |
| Dependent | Sequential query decomposition |
| Insufficient evidence | Additional retrieval and verification |

![Adaptive RAG](images/adaptive_rag_architecture.png)

The objective is to dynamically balance extraction accuracy,
computational cost and response latency.

Status: Proposed. Implementation and validation pending.

### Implementation

The query decomposition experiment is divided into two files:

- query_decomposition_test.py: Experimental execution and comparison.
- support_functions.py: Reusable processing and retrieval functions.

Run the experiment using:

```bash
python query_decomposition_test.py
```

### Research Limitations

The reported results represent selected individual benchmarks
rather than statistically representative averages.

API costs are estimates based on the pricing assumptions
used in the implementation.

Direct query costs including initialisation remain unverified.

### Future Research

- Implement sequential query decomposition.
- Develop a query classification mechanism.
- Implement adaptive retrieval strategy selection.
- Introduce evidence completeness verification.
- Benchmark accuracy, cost and latency across larger datasets.
- Evaluate the reliability of automated strategy selection.


## Datasets

The experiments use documents of varying lengths and the
MuSiQue multi-hop question answering dataset.

### MuSiQue Attribution

Trivedi et al. (2022).
MuSiQue: Multi-hop Questions via Single-hop Question Composition.

Source: https://github.com/StonyBrookNLP/musique

Dataset licence: Creative Commons Attribution 4.0
https://creativecommons.org/licenses/by/4.0/


### MuSiQue Dataset Download

Due to its size, the MuSiQue dataset is not included
in this repository.

To reproduce the experiments:

1. Visit https://github.com/StonyBrookNLP/musique
2. Locate the Data section in the official README.
3. Download the dataset using the provided download link.
4. Extract the required dataset files.
5. Create a data directory in the root of this repository.
6. Place the required dataset files inside the data directory.

The dataset is distributed under the CC BY 4.0 licence.

Reference:
Trivedi et al. (2022).
MuSiQue: Multi-hop Questions via Single-hop Question Composition.

