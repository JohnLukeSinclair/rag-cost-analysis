from openai import OpenAI
import numpy as np
import re
import math
import json


def get_blocks(text: str, block_len: int, block_overlap: int) -> list[str]:

    if not 0 <= block_overlap < block_len:
        raise ValueError("Invalid block parameters")

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s for s in sentences if s]

    text_blocks = []
    step = block_len - block_overlap

    for i in range(0, len(sentences), step):

        text_blocks.append(
            " ".join(sentences[i:i + block_len])
        )

        if i + block_len >= len(sentences):
            break

    return text_blocks


def similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def embed(client: OpenAI, text: str):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding, response.usage.total_tokens


def get_embeddings(client: OpenAI, texts: list[str]) -> tuple[list[list[float]], int]:

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
        encoding_format="float"
    )

    embeddings =  [
        item.embedding
        for item in sorted(response.data, key=lambda x: x.index)
    ]

    return embeddings, response.usage.total_tokens


# def retrieve_blocks(blocks: list[str], scores: list[float], k=5, threshold=0):
#     indices = np.argsort(scores)[::-1]

#     return [
#         blocks[i]
#         for i in indices[:k]
#         if scores[i] >= threshold
#     ]


def retrieve_blocks(blocks, scores, ratio=0.8):

    indices = np.argsort(scores)[::-1]

    threshold = max(scores) * ratio

    return [
        blocks[i]
        for i in indices
        if scores[i] >= threshold
    ]


def get_response(client: OpenAI, instructions: str, context: str, query: str) -> tuple[str, int, int]:
    response = client.responses.create(
        model="gpt-6-luna",
        instructions=instructions,
        input=f'Context: \n {context} \n\n Query: \n {query} \n\n Return the response as a valid JSON object.',
        reasoning={"effort": "none"},
        max_output_tokens=200,
        text={
            "format": {
                "type": "json_object"
            }
        }
    )

    return (
        response.output_text,
        response.usage.input_tokens,
        response.usage.output_tokens
    )


def get_subqueries(client: OpenAI, query: str) -> tuple[list[str], int, int]:

    instructions = """
    Decompose the query into independent subqueries.

    Each subquery must:
    1. Address a distinct information requirement.
    2. Be understandable independently.
    3. Retain relevant entities and context.
    4. Be suitable for semantic similarity retrieval.

    If the query contains only one information requirement,
    return it as a single subquery.

    Do not answer the queries.
    """

    response = client.responses.create(
        model="gpt-6-luna",
        instructions=instructions,
        input=query,
        reasoning={"effort": "none"},
        max_output_tokens=200,
        text={
            "format": {
                "type": "json_schema",
                "name": "query_decomposition",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "subqueries": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    },
                    "required": ["subqueries"],
                    "additionalProperties": False
                }
            }
        }
    )

    return (
        json.loads(response.output_text)["subqueries"],
        response.usage.input_tokens,
        response.usage.output_tokens
    )


def initialise_rag(client, text, block_len=3, block_overlap=1):

    blocks = get_blocks(text, block_len, block_overlap)

    embedding_vectors, embedding_tokens = get_embeddings(
        client, blocks
    )

    return blocks, embedding_vectors, embedding_tokens


def get_rag_response(client, instructions, blocks, block_embedding_vectors, query) -> tuple[str, int, int, int]:

    # embed queries

    query_embedding_vector, embedding_tokens = embed(client, query)

    # score block-s_query similarity

    scores = [similarity(block_EV, query_embedding_vector) for block_EV in block_embedding_vectors]

    # get blocks with highest relevance to sub queries

    relevant_blocks = retrieve_blocks(blocks, scores)

    context = '\n\n'.join(relevant_blocks)

    # get final response from LLM

    response, response_input_tokens, response_output_tokens = get_response(client, instructions, context, query)

    embedding_tokens = embedding_tokens
    input_tokens = response_input_tokens
    output_tokens = response_output_tokens

    return response, embedding_tokens, input_tokens, output_tokens


def get_rag_query_decomposition_response(client, instructions, blocks, block_embedding_vectors, query) -> tuple[str, int, int, int]:

    # get sub-queries from original query using LLM

    sub_queries, sq_input_tokens, sq_output_tokens = get_subqueries(client, query)

    # embed sub-queries

    sub_query_embedding_vectors, sq_embedding_tokens = get_embeddings(client, sub_queries)

    # score block-s_query similarity

    scores_array = [[similarity(block_EV, sub_query_EV) for block_EV in block_embedding_vectors] for sub_query_EV in sub_query_embedding_vectors]

    # get blocks with highest relevance to sub queries

    relevant_blocks = []

    for scores in scores_array:
        potential_blocks = retrieve_blocks(blocks, scores, ratio=0.7)

        for block in potential_blocks:
            if block not in relevant_blocks:
                relevant_blocks.append(block)

    context = '\n\n'.join(relevant_blocks)

    # get final response from LLM

    response, response_input_tokens, response_output_tokens = get_response(client, instructions, context, query)

    embedding_tokens = sq_embedding_tokens
    input_tokens = sq_input_tokens + response_input_tokens
    output_tokens = sq_output_tokens + response_output_tokens

    # print("Original query:", query)
    # print("Subqueries:", sub_queries)
    # print("Number of subqueries:", len(sub_queries))
    # print("Retrieved blocks:", len(relevant_blocks))

    return response, embedding_tokens, input_tokens, output_tokens


def calculate_cost(
    embedding_tokens: int,
    input_tokens: int,
    output_tokens: int
) -> float:

    EMBEDDING_PRICE = 0.02
    INPUT_PRICE = 0.10
    OUTPUT_PRICE = 0.50

    return (
        embedding_tokens * EMBEDDING_PRICE
        + input_tokens * INPUT_PRICE
        + output_tokens * OUTPUT_PRICE
    ) / 1_000_000

