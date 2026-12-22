
---
# Day 1

Did some basic research of the pipeline:

Data:
- MediaWiki API for crawling the SkyBlock wiki.
- Need some way to get the webpage information and then organise it neatly and chunk it.
- Local cache and incremental updates to check whether the vector database needs to be updated.

RAG framework:
- LangChain to construct the RAG pipeline.
- The embedding model uses CUDA to turn information into vectorised information.
- Use ChromaDB to store information.
- Chunking strategy with `RecursiveCharacterTextSplitter`.
- Qwen is the main LLM that uses the information.

Getting Qwen set up:
- Install the latest NVIDIA graphics drivers (that's why I was stuck for one hour).
- Get the CUDA Toolkit to link WSL to the GPU.
- Install Ollama and the lightweight Qwen model (Qwen 2.5:3b).
- It is so fast!

---
# Day 2

Spent the whole day trying to get scraping to work.

Initially copy pasted a lot of Gemini code but knew it was a stupid idea.
- Focused on getting one page to work.
- Had to configure the correct MediaWiki API and used special requests just to bypass the TLS fingerprint for error 403.
- Trying to get tables in Markdown format.
- Trying to get contiguous data in order for better context retrieval.

But right now it's just super hard because I need to focus on the formatting and make sure that when I do a get_all_pages function it actually correctly cuts and segments each page into necessary parts before chunking etc.

---
# Day 3

Scraping is almost there some small bugs.
- Ignored elements which didn't contribute to the main output.
- Used Unicode to ignore additional symbols.
- Headings are prepended with title page for bonus context.
- Bullet points properly indented.
- Core information is preserved in whole lines.

Need to think about mathematical equations now.
- Got the subscripting working and all the other equations and the formatting is fine.
- It's just this one weird Unicode instance of text that isn't normal and soup scrapes it as it is so I need to take that text and somehow format it using something but everything I try keeps not changing it at all and it's an `<mtext>` element and all the other `<mtext>` elements are formatted fine cuz they aren't this weird Unicode thing.

---
# Day 4

Still focused on scraping at this point and realised it's a bigger data engineering problem that I'd initially envisioned.

At this point my main goal is:
- Request page.
- Clean and parse.
- Output.

But the problem is that I keep running into a lot of edge cases where I'm not entirely sure whether my set of rules will apply to every webpage, so I have to adjust to a more broad strategy that flags errors as they come up instead of trying to account for everything at the start.

Not much progress today but fixed the formatting bug with the alphanumeric mathematical text and the sigma symbol so now I need to start thinking about scaling from single page to `get_all_pages()` with a focus on a batch of something like 50 pages and a way to catch errors as they come up by looking for generic rules that don't make sense or some garbage, combined with hand review just to make sure everything is going okay.

However, scraping APPEARS to be 95% complete, it's just the 5% of hidden edge cases that need to be uncovered now.

---
# Day 5

First plan of action was realising the parsing process is expensive and I can't afford to parse every page and cache it so it's better to change the order of operations:
- Cache the raw HTML instead of the parsed file.
- If the cached raw HTML exists in the cached database, get the HTML from there and parse it instantly (bypassing the bottleneck of slow API request TCP handshakes).

Also have to build smoke tests so that I can implement error logging for batch running:
- Batch running needs to be hand inspected for around 20 or so documents just to check for missing information by comparing the actual URL vs. the API content.
- Smoke tests are run on every batch test, observing for:
	- Empty output or little output.
	- Structural issues with prose lines.
	- Too much output.
	- Broken markdown format.
	- Leaked HTML markup tags.

The smoke tests were good, but I added a formal debugger so that when I run a batch, I can store all of the errors and the specific type of smoke test error that they failed. At this point, my goal is to keep scaling up and run hundreds of pages in a batch at the same time and work on the scraper by patching edge cases incrementally until I achieve 100% coverage. It should take a few days at most since it is a very simple process with Gemini.

However, I need to think about the fact that when I do a batch run with the API, it looks for all the pages incrementally. If there were a way to use a seeded random API request that got random pages, it would be better for finding errors since alphabetically sorted content is likely to be correlated by the same author who used the same styling elements for each webpage, and I might discover more errors by using a more random approach.

I'm not going to lie: when they said in YouTube videos that 90% of your time would be cleaning data, I mostly thought it was a joke. However, I've seriously spent every single day except the first day cleaning data and getting it into a structured, generalised output.

---
# Day 6

Scraping is over 99% complete now. The program is running right now, and after 1,000 entries, there are only four smoke test issues. I think I should double-check the comprehensiveness of the smoke tests, but right now I'll let it run because I want to get all the pages cached in the database so it will be instant to run and check for errors again if I want to recheck with new smoke test conditions.

At this point, since the parsing is done, it is time to start thinking about the next step: chunking and storing in a vector database. Conceptually, RAG follows the idea that information has a numerical value attached to it that lives in a high-dimensional space, and we use Euclidean distance to match semantically similar words and sentences by chunking the prompt and choosing the closest concepts in the dimensional space to include in the final output.

Now I need to brush up on the theory and make sure that everything I just said makes sense. Once I iron it out, I need to convert that theory into code and start working on the chunker, which is going to be a new and exciting Git branch.

I've done so many changes now:
- Significant edge case adjustment based on specific HTML elements that are formatted differently across different webpages.
- Adjusted smoke test to preserve mandatory information and discard little or useless information.
- Develop a testing pipeline that looks for impurities and spits out the official wiki page in which I manually observe the HTML elements to see why the parser threw out rubbish.

---
# Day 7

Testing pipeline was made with Copilot but I need to verify them by hand and make sure nothing is missing.

All entries have zero errors, but I'm sure there are going to be hidden errors that were not covered by the smoke tests that do not pass everything.

It is time to start working on the chunking part of the program. The general structure appears to need to be as follows:
- Markdown splitter to make sure the markdown sections and tables are preserved.
- Text splitter to properly chunk the text.
- Embedding model turns chunks into vectorised embeddings in 384 dimensions with `all-MiniLM-L6-v2`.
- Store embeddings in ChromaDB.

---
# Day 8

Barely did much work because of actual work I had to do, but I am in the process of finalising the chunker. The key area for improvement is the way of storing tables. MiniLM can only chunk within a certain context window, so it is better to keep textual chunks small. For tabular chunks that would get truncated, we can store that information as KV pairs where the key is the table header and the value is the actual Markdown information stored somewhere else.

I added generic smoke tests as well and they didn't throw many errors and I spotted one edge case in "Commands" where the actual webpage was broken which threw off the entire table so I'll need to create a single instance workaround for that page which does suck a bit.

---
# Day 9

- Added KV pairings to tables so that MiniLM does not exceed the 256-token window and cut table information.
- Need to fix some edge case bugs with enchantments showing price information from bazaar and commands still showing the malformed wiki information.

Okay so I fixed the edge case bugs but realised that chunking is bringing more bugs:
- Need to make sure KV tables are being stored into separate chunks instead of merging into big chunks.

---
# Day 10

I missed this day of documentation, but essentially I fixed the KV pairing issue by properly parsing the Markdown for tables so the minion table is properly formatted and chunked.

I also oneshotted `embeddings.py` which essentially uses the sentence transformers model to chunk and retrieve the chunks based on semantic similarity and with some very bare bones testing it was able to provide a suitable response, I'll have to think about more rigorous testing later and fine tuning the model because I can tell that while it's accurate and can provide useful information, it is going to rank the top chunk as some garbage sometimes.

I also reorganised the entire file structure since everything was dumped into an ingestion folder but now we're golden.
```
.
├── README.md
├── data
│   ├── chroma_db
│   │   ├── 1f0d11fc-e2a2-4e26-b1f9-3948d4156c50
│   │   │   ├── data_level0.bin
│   │   │   ├── header.bin
│   │   │   ├── index_metadata.pickle
│   │   │   ├── length.bin
│   │   │   └── link_lists.bin
│   │   └── chroma.sqlite3
│   └── hypixel_cache.db
├── logs
│   ├── mtext_debug.txt
│   ├── potential_chunk_errors.log
│   └── potential_errors.log
├── requirements.txt
├── scripts
│   ├── __pycache__
│   │   └── test_chunk.cpython-310-pytest-9.2.0.pyc
│   ├── inspect_cache.py
│   ├── inspect_pages.py
│   ├── test_chunk.py
│   └── view_error_pages.py
├── src
│   └── hypixel_sb_rag
│       ├── __init__.py
│       ├── __pycache__
│       │   ├── __init__.cpython-310.pyc
│       │   └── config.cpython-310.pyc
│       ├── config.py
│       ├── index
│       │   ├── __init__.py
│       │   ├── __pycache__
│       │   │   ├── __init__.cpython-310.pyc
│       │   │   └── embeddings.cpython-310.pyc
│       │   └── embeddings.py
│       ├── ingest
│       │   ├── __init__.py
│       │   ├── __pycache__
│       │   │   ├── __init__.cpython-310.pyc
│       │   │   ├── chunker.cpython-310.pyc
│       │   │   └── scraper.cpython-310.pyc
│       │   ├── chunker.py
│       │   └── scraper.py
│       └── query
│           ├── __init__.py
│           └── rag.py
└── tests
    ├── __pycache__
    │   ├── test_cli_entrypoints.cpython-310-pytest-9.2.0.pyc
    │   └── test_scraper.cpython-310-pytest-9.2.0.pyc
    ├── test_cli_entrypoints.py
    └── test_scraper.py

16 directories, 37 files
```

---
# Day 11

Now I'm going to focus on getting Qwen working. Essentially, the pipeline works as follows:
- Scrape web pages.
- Convert them into 256-token window readable chunks.
- Use MiniLM to convert those chunks into embeddings and store them in ChromaDB's vector database.
- Use Qwen to retrieve the most semantically important chunks and convert them into meaningful text.

I had originally thought that since the end goal is to port it into an actual Java mod, we can follow some sort of design paradigm where we send async requests to a backend that runs it, but I somehow didn't realise that there is a startup time for things to load in the background. We want to initialise all the models at the start so requests are computed ASAP. I also want to think about whether it is possible to just download MiniLM since I'm pretty sure it is currently using an API call (how do I not know this?)

Now I did some things:
- Didn't realise you could just download MiniLM weights and load entirely locally so it only has to load once at the beginning, then using a curl query is INSTANT (perfecttt)
- Querying is all put in place. Qwen generates concise text and Markdown tables quite well overall, but there are some issues:
	- Sometimes doesn't know what's going on.
	- MiniLM needs to be taught SkyBlock specific vocab since semantic matching ain't working entirely perfectly.
	- The entire process needs to have some tests since I want to know what the inference part is actually generating and knowing that it's not rubbish content.

Now I'm at the point where I've installed IntelliJ with the student licence and I'm going to try building my first mod in Java, but I honestly have no idea how this is going to go since I've never made a mod before, so I'm probably just going to be staring at a template. The goal for now is baby steps:
- Load a blank mod first in Fabric 26.2.
- Build an echo command so "/ask" is recognised in the chat.
- Send async requests to the FastAPI server and get content back.
- Polish the output and fix everything, package it all up into a `.jar` to publish in Modrinth.

Okay more things done:
- Installed IntelliJ and downloaded a template online with a lot of the Fabric mod information so I barely had to do anything at all, it was pretty lit.
- There's a lot of stuff in Java that kind of makes no sense but is entirely self explanatory at the same time.
	- Java is compiled, but since we're packaging into a `.jar`, we are not just compiling; we are building, which appears to combine compilation and packaging.
	- The template revolves around a metadata driven approach where you define what you want and a lot of the fields fill in automatically, particularly in the `Fabric.mod.json` file.
	- The only functionality section is derived within a single `.java` file, and it just sends and receives a request to a local Python server, so it is far less complex than I imagined.
	- The only hard part was figuring out how to intercept a command in the chat and transform that to functionality but there's already an abstraction that does that for you... I love how abstracted everything was for this process. Was a bit long figuring where to find the syntax for the function that grabs the chat text though.

Now I just need to test it and get it running, make sure the `/ask` command is working, and if it is, then I will add async request functionality. However, I'm in the office right now, so I will not be playing Minecraft just yet. I am feeling a lot of momentum and finished work ages ago, so I'm going to go home and finish this today, then think about how to refine the search process further.

Okay I went into a private booth in the office since I was feeling the URGENT need to work on it:
- Managed to get the mod to load in with Fabric and the API; it was very simple actually. All you had to do was put the `.jar` file in Modrinth with a Fabric API mod. Thank you, Modrinth, for having useful UI abstractions. Crazy how a hobby project is better than professional software developers at this company powerhouse pharmaceutical, honestly.
- Eventually got it to load; it was a bit tricky because there is a different encoding system and syncing WSL locally to the client running from Windows took a bit of effort, but since it is just running a server, I just had to send the right command to the server and it would be executed.

From the following days, I'm going to work on fixing Qwen, the chunker, and the embedding tool since whenever I /ask a prompt it's never returning exactly what I want or it's giving a bad prompt so I'll have to refine the system prompt and figure out how to get the MiniLM model to retrieve the chunks that are actually important by attaching semantic understanding to the Hypixel SkyBlock vocabulary.

---
# Day 12

I'm targeting each element at a time, and the biggest area for improvement is the chunking/retrieval section of the pipeline. Qwen can roughly generate the right sort of content, but there needs to be stronger filtering on what we include. That can be controlled with more strength at the retrieval level by ensuring we get chunks that are actually relevant. This is split into two parts:
- Ensuring MiniLM is choosing semantically important chunks.
- Ensuring that chunks contain enough information to be usefully interpreted for future reference.

Right now, the thing to work on is chunking. Observe this case:

- I asked how to obtain an ornate zombie sword:

```
[FAIL] ornate_zombie_sword | Hit@4: False (rank=None) | CtxKWs: False | AnsKWs: False | Clean: True
       Retrieved           : [('Zombie Sword', 'Infobox Summary', 0.678), ('Florid Zombie Sword', 'Infobox Summary', 0.678), ('Ornate Zombie Sword', 'Infobox Summary', 0.674), ('Undead Sword', 'Undead Sword - Shop Purchase', 0.67)]
       Answer              : • The Ornate Zombie Sword can be obtained by purchasing it from the Weaponsmith for 100 Coins.
- [Source 4: Undead Sword - Shop Purchase]...
```
It spat out an answer for the undead sword thinking it was the ornate sword, even though it was able to fetch the page for the ornate zombie sword infobox summary it wasn't enough for Qwen to realise that it was the important chunk necessary for chunking. So let's ensure chunks are containing information that semantically matches the prompt.

Step 1 is to coalesce the infobox summary into one chunk and see how much that actually affects the retrieval process, as well as incorporate exact title matching being worth more weight, and incorporate reciprocal rank fusion:
- Can merge similar chunks together if semantically similar out of k=24 choices.

---
# Day 13

Added some RAG system prompt changes to prevent hallucination, trying to refine keyword selection to ensure we get the right information we want.

Need to rerun embeddings.py.

---
# Day 14

Didn't really document last time I was developing because I got lazy, but essentially I need to fix the hallucination. But why is it hallucinating in the first place?
- Overconfidence in certain sources over others.
- Inability to understand tabular data.

So we need to come up with solutions:
- For overconfidence in other sources, we need to refine the system prompt to pay closer attention to the wording of the prompt in order to decide what sources are necessary to extract from, even if there is semantic similarity.

But ultimately, this is just an iteration that is built off the same issue. Qwen and MiniLM are inherently weak models, limited by their parameterisation. The only way to get around this is to make their job easier by parsing and encoding information in a more digestible way for MiniLM to encode.

I initially thought that we should use a graphical neural network or have some form of graphical representation to connect bits of knowledge together so that we can create multi-step reasoning by hand without needing a powerful model that already has multi-step reasoning, but the easiest way to go about this is to check the `<a href>` links in the pages and connect information like that. We only need one lookahead token, and we've got two-step reasoning, which should refine the accuracy significantly. But that means we need to change the logic in `scraper.py`. We're already storing the raw HTML in the Hypixel cache; we just need to make it so parsed pages are now connected.

---
# Day 15

Now as part of the scraping, we are building a linked connection based on the pages. Now comes the ultimate scary part, injecting the 1-hop link expansion into the embeddings and seeing if it's actually going to know if the connections are linked up. I'm going to clarify this a little bit more because ultimately relying on a model to encode embeddings is kind of scary because it's not deterministic and you ultimately operate it like a black box. So I'll see if there's a way for some level of traceability/explainability so I can ensure that a linked structure is gonna help.

---
# Day 16

I'll stick to using less words for today since I'm feeling lazy:
- Non-determinism of responses, despite having a seeded embedding and language model (???)
- Ambiguity of two chunks both suffixed with " - Crafting"
- Upgrading mistaken for Obtaining
- Essence craft relating to craft instead of upgrade

Possible solutions that I'll try:
- Classify the `chunk_role` metadata deterministically with a section heading to clearly separate concerns
- Add some hard logic in the query section to clarify the concern involved in the prompt

Another key area that needs to be speed up is the embedding generation process:
- Generating the embeddings themselves is actually a rapid process
- Going through the database and parsing and generating chunks is the expensive process

There are some ways to get around things:
- Switch to `lxml` instead of `html.parser`
- Small fixes such as preloading the markdown splitter and the character splitter
- Parallise parse-chunk process

That should reduce the time for the embedding generation proceses from ~1hr to 20-25 minutes, which will be a significant improvement.

Update: The embedding generation time was cut in half, around ~35 minutes which is actually pretty good. Along with some other things:
- Evaluation test dataset increased to 49 test cases
- Exposed some underlying issues in RAG pipeline

Issues:
- Over-refusal for non-craftable items, i.e. saying "I don't have enough information" despite retrieving the most relevant page with all of the information but choosing to ignore 
- Retrieval of junk titles that contain the words "Hypixel", "Skyblock", "Wiki" and "Minecraft"
- Obtaining the wrong tabular information 
- Heading path not passed correctly to chunk classifier
- Scraper cannot tell apart 1 stars from 5 stars due to Unicode symbols only differing by HTML colour tags

---
# Day 17

Sticking to brevity again since motivation is dropping over the Christmas break but little work is better than no work:
- Stars are converted to textual format (e.g. 1-star, 5-star, 12-star, etc.) for distinction

