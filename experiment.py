
from openai import OpenAI
import numpy as np
import re
import math


def get_blocks(text: str, block_len: int,
               block_overlap: int) -> list[str]:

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


def embed(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )

    return response.data[0].embedding, response.usage.total_tokens


def retrieve_blocks(blocks, scores, k=5, threshold=0):
    indices = np.argsort(scores)[::-1]

    return [
        blocks[i]
        for i in indices[:k]
        if scores[i] >= threshold
    ]


client = OpenAI()

instructions = """
    Extract the requested information from the input.
    Return only a valid JSON object.
    Use descriptive keys in snake_case.
    Preserve the appropriate data types.
    Use null if requested information is unavailable.
    Do not include explanations or Markdown.
    """

text = """
    The town of Westbrook was established in 1842 and is known
    for its agricultural markets and historic architecture.
    The local economy primarily relies on manufacturing,
    agriculture and retail businesses.

    John Sinclair is a trader who operates at the central
    market. He specialises in purchasing and reselling
    electronic components imported from Germany and Japan.

    The town has three primary schools, two secondary schools
    and a public library containing over 25,000 books.
    The library operates from Monday to Saturday.

    Sarah Mitchell is a mechanical engineer who graduated
    from university in 2022. She currently works for a
    company specialising in industrial automation.

    John began trading electronic components when he was
    16 years old. He has now been operating his business
    for three years. His current age is 19.

    The Westbrook railway station was renovated in 2018.
    Approximately 4,000 passengers use the station daily.

    Michael Thompson owns a computer repair business.
    He is 34 years old and employs six technicians.
    His company generated R850,000 in revenue last year.

    John purchases approximately 450 electronic components
    each month. His average monthly revenue is R32,000,
    with operating expenses of R21,500.

    The annual Westbrook agricultural festival takes place
    in September. Visitors can purchase locally produced
    food, furniture and handmade clothing.

    John intends to expand his trading business into
    industrial sensors and embedded computing equipment.
    He currently employs two part-time assistants.
"""

query = "What is the traders name and age?"

blocks = get_blocks(text, 3, 1)

# Generate block embeddings and record token consumption

block_vectors = []
block_embedding_tokens = 0

for block in blocks:
    vector, tokens = embed(block)
    block_vectors.append(vector)
    block_embedding_tokens += tokens

query_vector, query_embedding_tokens = embed(query)

# Calculate embedding costs

embedding_tokens = (
    block_embedding_tokens + query_embedding_tokens
)

indexing_cost = block_embedding_tokens * 0.02 / 1_000_000

query_embedding_cost = query_embedding_tokens * 0.02 / 1_000_000

embedding_cost = indexing_cost + query_embedding_cost

# Similarity search and retrieval

scores = [
    similarity(block_vector, query_vector)
    for block_vector in block_vectors
]

relevant_blocks = retrieve_blocks(blocks, scores, 2)

context = "\n\n".join(relevant_blocks)

# print(context)

# FULL TEXT PROCESSING

print("\n" + "=" * 50)
print("FULL TEXT PROCESSING")
print("=" * 50)

response = client.responses.create(
    model="gpt-6-luna",
    instructions=instructions,
    input=f'Context: \n {text} \n\n Query: \n {query}',
    reasoning={"effort": "none"},
    max_output_tokens=200
)

print("Response:", response.output_text)
print("Input tokens:", response.usage.input_tokens)
print("Output tokens:", response.usage.output_tokens)
print("Total tokens:", response.usage.total_tokens)

full_text_cost = (
    response.usage.input_tokens * 0.10
    + response.usage.output_tokens * 0.50
) / 1_000_000

print(f"LLM cost: ${full_text_cost:.8f}")

# RAG PROCESSING

print("\n" + "=" * 50)
print("RAG PROCESSING")
print("=" * 50)

response = client.responses.create(
    model="gpt-6-luna",
    instructions=instructions,
    input=f'Context: \n {context} \n\n Query: \n {query}',
    reasoning={"effort": "none"},
    max_output_tokens=200
)

print("Response:", response.output_text)
print("Input tokens:", response.usage.input_tokens)
print("Output tokens:", response.usage.output_tokens)
print("Total LLM tokens:", response.usage.total_tokens)

llm_cost = (
    response.usage.input_tokens * 0.10
    + response.usage.output_tokens * 0.50
) / 1_000_000

rag_cost = llm_cost + embedding_cost

recurring_cost = llm_cost + query_embedding_cost

# EMBEDDING STATISTICS

print("\n" + "=" * 50)
print("EMBEDDING STATISTICS")
print("=" * 50)

print("Total blocks:", len(blocks))
print("Retrieved blocks:", len(relevant_blocks))
print("Block embedding tokens:", block_embedding_tokens)
print("Query embedding tokens:", query_embedding_tokens)
print("Total embedding tokens:", embedding_tokens)

print(f"\nBlock embedding cost: ${indexing_cost:.8f}")
print(f"Query embedding cost: ${query_embedding_cost:.8f}")
print(f"Total embedding cost: ${embedding_cost:.8f}")

# COST COMPARISON

print("\n" + "=" * 50)
print("COST COMPARISON")
print("=" * 50)

print(f"Full text cost:       ${full_text_cost:.8f}")
print(f"RAG LLM cost:         ${llm_cost:.8f}")
print(f"RAG embedding cost:   ${embedding_cost:.8f}")
print(f"Total RAG cost:       ${rag_cost:.8f}")
print(f"Recurring RAG cost:   ${recurring_cost:.8f}")

initial_saving = (1 - rag_cost / full_text_cost) * 100

recurring_saving = (
    1 - recurring_cost / full_text_cost
) * 100

print(f"\nInitial cost reduction:   {initial_saving:.2f}%")
print(f"Recurring cost reduction: {recurring_saving:.2f}%")

# BREAK EVEN CALCULATION

if full_text_cost > recurring_cost:

    break_even = max(1, math.ceil(
        indexing_cost / (full_text_cost - recurring_cost)
    ))

    print(f"Break even point: {break_even} queries")

else:
    print("RAG does not provide a recurring cost advantage.")

# TOTAL EXPERIMENT COST

print(f"\nTotal experiment cost: ${full_text_cost + rag_cost:.8f}")
