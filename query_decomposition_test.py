# RAG01 = RAG query without query decomposition
# RAG02 = RAG query with query decomposition

from openai import OpenAI
from pathlib import Path
import json

from support_functions import *

text_dir = Path(__file__).resolve().parent / "text"

documents = {
    "short": (text_dir / "Short.txt").read_text(encoding="utf-8"),
    "medium": (text_dir / "Medium.txt").read_text(encoding="utf-8"),
    "long": (text_dir / "Long.txt").read_text(encoding="utf-8")
}

client = OpenAI()

instructions = """
    Extract the requested information from the input.
    Return only a valid JSON object.
    Use descriptive keys in snake_case.
    Preserve the appropriate data types.
    Use null if requested information is unavailable.
    Do not include explanations or Markdown.
    """

with open("data/musique.jsonl", encoding="utf-8") as file:
    dataset = [json.loads(line) for line in file]

test = dataset[0]

text = test["context"]
query = "Which television network aired the animated series Beethoven, who composed the music for Here Comes the Boom, and in which city was Marius Weyers born?"
expected_answers = {
    "television_network": "CBS",
    "music_composer": "Rupert Gregson-Williams",
    "birth_city": "Johannesburg"
}

print("Word count:", len(text.split()))
print("Query:", query)
print("Expected answers:", expected_answers)

# text = documents["long"]

# query = "At the launch review, 143 advance-booking places have been sold. The official forecast for the first public sailing shows sustained wind of 24 knots and gusts of 29 knots. Should the pilot postpone or proceed? Explain how both rules apply and, if it proceeds, give the scheduled launch date and departure pier."

# initialize RAG

blocks, block_embedding_vectors, block_embedding_tokens = initialise_rag(client, text)

# Normal query with no RAG

response, input_tokens, output_tokens = get_response(client, instructions, text, query)

# RAG query without query decomposition

response_RAG01, embedding_tokens_RAG01, input_tokens_RAG01, output_tokens_RAG01 = get_rag_response(client, instructions, blocks, block_embedding_vectors, query)

# RAG query with query decomposition

response_RAG02, embedding_tokens_RAG02, input_tokens_RAG02, output_tokens_RAG02 = get_rag_query_decomposition_response(client, instructions, blocks, block_embedding_vectors, query)

print(f'QUERY\n')

print(query)

print(f'\nNORMAL QUERY RESPONSE\n')

print(response)

print(f'\nRAG WITHOUT QUERY DECOMPOSITION RESPONSE\n')

print(response_RAG01)

print(f'\nRAG WITH QUERY DECOMPOSITION RESPONSE\n')

print(response_RAG02)

# Calculate initialisation cost

initialisation_cost = calculate_cost(
    block_embedding_tokens, 0, 0
)

# Calculate execution costs

cost_normal = calculate_cost(
    0, input_tokens, output_tokens
)

cost_RAG01 = calculate_cost(
    embedding_tokens_RAG01,
    input_tokens_RAG01,
    output_tokens_RAG01
)

cost_RAG02 = calculate_cost(
    embedding_tokens_RAG02,
    input_tokens_RAG02,
    output_tokens_RAG02
)

# Calculate total costs

total_cost_normal = cost_normal
total_cost_RAG01 = initialisation_cost + cost_RAG01
total_cost_RAG02 = initialisation_cost + cost_RAG02

# Calculate execution cost savings

savings_RAG01 = (
    (cost_normal - cost_RAG01) / cost_normal * 100
)

savings_RAG02 = (
    (cost_normal - cost_RAG02) / cost_normal * 100
)

# Total LLM tokens

llm_tokens_normal = input_tokens + output_tokens

llm_tokens_RAG01 = (
    input_tokens_RAG01 + output_tokens_RAG01
)

llm_tokens_RAG02 = (
    input_tokens_RAG02 + output_tokens_RAG02
)

# Total embedding tokens

total_embedding_tokens_RAG01 = (
    block_embedding_tokens + embedding_tokens_RAG01
)

total_embedding_tokens_RAG02 = (
    block_embedding_tokens + embedding_tokens_RAG02
)

# Display comparison

print("\nARCHITECTURE COMPARISON\n")

rows = [
    ("Initialisation embedding tokens",
     0, block_embedding_tokens, block_embedding_tokens),

    ("Query embedding tokens",
     0, embedding_tokens_RAG01, embedding_tokens_RAG02),

    ("Total embedding tokens",
     0, total_embedding_tokens_RAG01, total_embedding_tokens_RAG02),

    ("LLM input tokens",
     input_tokens, input_tokens_RAG01, input_tokens_RAG02),

    ("LLM output tokens",
     output_tokens, output_tokens_RAG01, output_tokens_RAG02),

    ("Total LLM tokens",
     llm_tokens_normal, llm_tokens_RAG01, llm_tokens_RAG02)
]

print(f"{'Metric':<35}{'Normal':>15}"
      f"{'RAG01':>15}{'RAG02':>15}")

for label, normal, rag01, rag02 in rows:

    print(f"{label:<35}{normal:>15,}"
          f"{rag01:>15,}{rag02:>15,}")


print("\nCOST COMPARISON (USD)\n")

cost_rows = [
    ("Initialisation cost",
     0, initialisation_cost, initialisation_cost),

    ("Execution cost",
     cost_normal, cost_RAG01, cost_RAG02),

    ("Total cost",
     total_cost_normal, total_cost_RAG01, total_cost_RAG02)
]

print(f"{'Metric':<35}{'Normal':>15}"
      f"{'RAG01':>15}{'RAG02':>15}")

for label, normal, rag01, rag02 in cost_rows:

    print(f"{label:<35}{normal:>15.8f}"
          f"{rag01:>15.8f}{rag02:>15.8f}")

print(f"\nRAG01 execution savings: {savings_RAG01:.2f}%")
print(f"RAG02 execution savings: {savings_RAG02:.2f}%")

