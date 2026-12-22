# Design note

## Chunking
- PyMuPDF extracts each line with its page number; header and footer are removed.
- The document's orange headings mark sections. A chunk never crosses a section.
- Long sections are split at about 1,400 characters with a 3-line overlap.
- A chunk that runs over a page break records both pages.
- Tables on PDF pages 4, 12 and 15 are images or lose their layout as text, so a
  Gemini vision model transcribes them into Markdown chunks when the app starts.

## Retrieval
- Two rankings: meaning (gemini-embedding-001, cosine similarity) and keywords (BM25).
- They are merged with reciprocal rank fusion, and the top 8 chunks are used.
- If embeddings are unavailable, keyword search still works.

## Prompt design
- The model (Gemini, temperature 0) may use only the numbered passages.
- It returns JSON: whether the answer was found, the answer, and passage numbers used.
- Page and section labels come from our stored data, not from the model.
- If the passages do not cover the question, the app replies that the information
  is not available.
- No answers are hard-coded.

## Page numbers
Citations show the PDF viewer page and the number printed on the page (one higher).
