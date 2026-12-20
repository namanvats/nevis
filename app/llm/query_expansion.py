from app.llm.base import LLMClient

EXPANSION_PROMPT = """\
An advisor is searching a wealth manager's client documents.
List a few alternative terms for the search query below: synonyms, and names of concrete
documents that would satisfy it. For example, "address proof" could be answered by a utility
bill, a bank statement or a rental agreement.
Reply with one term per line, without numbering, bullets or commentary.

Query: {query}"""


async def expand_query(llm: LLMClient, query: str) -> list[str]:
    """Return related search terms, without the query itself."""
    answer = await llm.complete(EXPANSION_PROMPT.format(query=query))
    terms = (line.strip() for line in answer.splitlines())
    unique_terms = dict.fromkeys(term for term in terms if term)
    return [term for term in unique_terms if term.casefold() != query.casefold()]
