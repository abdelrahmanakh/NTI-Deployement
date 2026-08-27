import sys
import traceback
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# ============================================================
# IMPORTS
# ============================================================

from src.ingestion import PDFLoader
from src.chunking import TextChunker
from src.embeddings import GeminiEmbedder
from src.vector_store import ChromaVectorStore
from src.retriever import Retriever
from src.generator import HybridGenerator
from src.youtube_processor import YouTubeProcessor
from src.podcast import PodcastGenerator


# ============================================================
# CONFIG
# ============================================================

CHROMA_DIR = "data/chroma"

COLLECTION_NAME = "documents"

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100

TOP_K = 3


# ============================================================
# PRINT HELPERS
# ============================================================

def print_header(title: str):

    print("\n")
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_success(message: str):

    print(f"✓ {message}")


def print_warning(message: str):

    print(f"⚠ {message}")


# ============================================================
# INITIALIZE COMPONENTS
# ============================================================

def initialize_components():

    print_header("INITIALIZING GEMINI EDURAG")

    # --------------------------------------------------------
    # Embeddings
    # --------------------------------------------------------

    print("\nInitializing embeddings...")

    embedder = GeminiEmbedder()

    print_success("Embedding model initialized.")

    # --------------------------------------------------------
    # Vector Store
    # --------------------------------------------------------

    print("\nInitializing ChromaDB...")

    vector_store = ChromaVectorStore(
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )

    print_success("ChromaDB initialized.")

    # --------------------------------------------------------
    # Retriever
    # --------------------------------------------------------

    retriever = Retriever(
        vector_store=vector_store,
        embedder=embedder,
        top_k=TOP_K,
    )

    print_success("Retriever initialized.")

    # --------------------------------------------------------
    # Hybrid Generator
    # --------------------------------------------------------

    print("\nInitializing AI generators...")

    generator = HybridGenerator()

    print_success(
        "Hybrid Generator initialized."
    )

    print(
        "\nGeneration fallback:"
        "\n  1. Gemini"
        "\n  2. Groq Model 1"
        "\n  3. Groq Model 2"
        "\n  4. Groq Model 3"
    )

    return (
        embedder,
        vector_store,
        retriever,
        generator,
    )


# ============================================================
# PROCESS PDF
# ============================================================

def process_pdf(
    pdf_path: str,
    embedder,
    vector_store,
):

    print_header("PDF PROCESSING")

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():

        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    print(
        f"\nPDF: {pdf_path.name}"
    )

    # --------------------------------------------------------
    # INGESTION
    # --------------------------------------------------------

    print_header("PDF INGESTION")

    loader = PDFLoader()

    documents = loader.load(
        pdf_path
    )

    if not documents:

        raise ValueError(
            "PDF ingestion returned no documents."
        )

    print_success(
        f"Loaded documents: {len(documents)}"
    )

    # --------------------------------------------------------
    # CHUNKING
    # --------------------------------------------------------

    print_header("CHUNKING")

    chunker = TextChunker(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    chunks = chunker.split(
        documents
    )

    if not chunks:

        raise ValueError(
            "No chunks were created from PDF."
        )

    print_success(
        f"Created chunks: {len(chunks)}"
    )

    # --------------------------------------------------------
    # EMBEDDINGS
    # --------------------------------------------------------

    print_header("EMBEDDINGS")

    texts = []

    valid_chunks = []

    for chunk in chunks:

        text = getattr(
            chunk,
            "text",
            "",
        )

        if text and text.strip():

            texts.append(
                text.strip()
            )

            valid_chunks.append(
                chunk
            )

    print(
        f"Valid texts: {len(texts)}"
    )

    if not texts:

        raise ValueError(
            "No valid texts available for embeddings."
        )

    print(
        "\nGenerating embeddings..."
    )

    embeddings = embedder.embed_batch(
        texts
    )

    if not embeddings:

        raise ValueError(
            "Embedding generation returned empty embeddings."
        )

    print_success(
        f"Generated embeddings: {len(embeddings)}"
    )

    # --------------------------------------------------------
    # VECTOR STORE
    # --------------------------------------------------------

    print_header("VECTOR STORE")

    vector_store.add_documents(
        chunks=valid_chunks,
        embeddings=embeddings,
    )

    print_success(
        "PDF documents stored in ChromaDB."
    )

    return valid_chunks


# ============================================================
# PROCESS YOUTUBE
# ============================================================

def process_youtube(
    youtube_url: str,
    embedder,
    vector_store,
):

    print_header("YOUTUBE PROCESSING")

    print(
        f"\nURL: {youtube_url}"
    )

    # --------------------------------------------------------
    # YouTube Processor
    # --------------------------------------------------------

    processor = YouTubeProcessor()

    documents = processor.process(
        youtube_url
    )

    if not documents:

        raise ValueError(
            "YouTube processing returned no documents."
        )

    print_success(
        f"YouTube chunks: {len(documents)}"
    )

    # --------------------------------------------------------
    # Embeddings
    # --------------------------------------------------------

    print_header("YOUTUBE EMBEDDINGS")

    texts = []

    valid_documents = []

    for document in documents:

        text = document.get(
            "text",
            "",
        )

        if text and text.strip():

            texts.append(
                text.strip()
            )

            valid_documents.append(
                document
            )

    print(
        f"Valid texts: {len(texts)}"
    )

    if not texts:

        raise ValueError(
            "No valid YouTube texts for embeddings."
        )

    print(
        "\nGenerating embeddings..."
    )

    embeddings = embedder.embed_batch(
        texts
    )

    if not embeddings:

        raise ValueError(
            "YouTube embedding generation failed."
        )

    print_success(
        f"Generated embeddings: {len(embeddings)}"
    )

    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    print_header("YOUTUBE VECTOR STORE")

    vector_store.add_documents(
        chunks=valid_documents,
        embeddings=embeddings,
    )

    print_success(
        "YouTube documents stored in ChromaDB."
    )

    return valid_documents


# ============================================================
# RETRIEVE
# ============================================================

def retrieve_documents(
    question: str,
    retriever,
):

    print_header("RETRIEVAL")

    print(
        f"\nQuestion:\n{question}"
    )

    documents = retriever.retrieve(
        question
    )

    print(
        f"\nRetrieved documents: "
        f"{len(documents)}"
    )

    for i, document in enumerate(
        documents,
        start=1,
    ):

        print(
            f"\n[{i}]"
        )

        print(
            f"Source: "
            f"{document.get('source', 'unknown')}"
        )

        print(
            f"Page: "
            f"{document.get('page', 'N/A')}"
        )

        # YouTube timestamps
        start_timestamp = (
            document.get(
                "start_timestamp"
            )
            or document.get(
                "timestamp_start"
            )
        )

        end_timestamp = (
            document.get(
                "end_timestamp"
            )
            or document.get(
                "timestamp_end"
            )
        )

        if start_timestamp:

            print(
                f"Timestamp: "
                f"{start_timestamp} -> "
                f"{end_timestamp or 'N/A'}"
            )

        print(
            f"Distance: "
            f"{document.get('distance', 'N/A')}"
        )

        print(
            document.get(
                "text",
                "",
            )[:700]
        )

    return documents


# ============================================================
# GENERATE ANSWER
# ============================================================

def generate_answer(
    question: str,
    retrieved_documents: list[dict],
    generator,
):

    print_header("GENERATION")

    print(
        "\nUsing Hybrid Generator:"
    )

    print(
        "Gemini → Groq fallback"
    )

    answer = generator.generate(
        question=question,
        retrieved_documents=retrieved_documents,
    )

    return answer


# ============================================================
# PODCAST
# ============================================================

def generate_podcast(
    topic: str,
    retrieved_documents: list[dict],
):

    print_header("PODCAST")

    if not retrieved_documents:

        raise ValueError(
            "No retrieved documents available "
            "for podcast generation."
        )

    podcast_generator = PodcastGenerator()

    print(
        "\nGenerating educational podcast..."
    )

    script, audio_path = (
        podcast_generator.generate(
            topic=topic,
            retrieved_documents=retrieved_documents,
            filename="edu_rag_podcast.wav",
        )
    )

    print_success(
        "Podcast script generated."
    )

    print(
        "\n"
        + "-" * 70
    )

    print(
        "PODCAST SCRIPT"
    )

    print(
        "-" * 70
    )

    print(
        script
    )

    print(
        "\n"
        + "-" * 70
    )

    print_success(
        f"Podcast audio saved to: {audio_path}"
    )

    return script, audio_path


# ============================================================
# MAIN
# ============================================================

def main():

    print_header(
        "GEMINI MULTIMODAL RAG"
    )

    try:

        # ====================================================
        # INITIALIZE
        # ====================================================

        (
            embedder,
            vector_store,
            retriever,
            generator,
        ) = initialize_components()

        # ====================================================
        # CHOOSE SOURCE
        # ====================================================

        print_header(
            "KNOWLEDGE SOURCE"
        )

        print(
            "\nChoose a source:"
        )

        print(
            "1. PDF"
        )

        print(
            "2. YouTube"
        )

        choice = input(
            "\nEnter choice [1/2]: "
        ).strip()

        # ====================================================
        # PDF
        # ====================================================

        if choice == "1":

            pdf_path = input(
                "\nEnter PDF path: "
            ).strip()

            process_pdf(
                pdf_path=pdf_path,
                embedder=embedder,
                vector_store=vector_store,
            )

        # ====================================================
        # YOUTUBE
        # ====================================================

        elif choice == "2":

            youtube_url = input(
                "\nEnter YouTube URL: "
            ).strip()

            process_youtube(
                youtube_url=youtube_url,
                embedder=embedder,
                vector_store=vector_store,
            )

        else:

            raise ValueError(
                "Invalid source choice."
            )

        # ====================================================
        # QUESTION
        # ====================================================

        question = input(
            "\nQuestion: "
        ).strip()

        if not question:

            raise ValueError(
                "Question cannot be empty."
            )

        # ====================================================
        # RETRIEVAL
        # ====================================================

        retrieved_documents = (
            retrieve_documents(
                question=question,
                retriever=retriever,
            )
        )

        if not retrieved_documents:

            print_warning(
                "No relevant documents were retrieved."
            )

            return

        # ====================================================
        # ANSWER
        # ====================================================

        answer = generate_answer(
            question=question,
            retrieved_documents=retrieved_documents,
            generator=generator,
        )

        # ====================================================
        # FINAL ANSWER
        # ====================================================

        print_header(
            "FINAL ANSWER"
        )

        print(
            answer
        )

        # ====================================================
        # PODCAST
        # ====================================================

        print_header(
            "PODCAST OPTION"
        )

        podcast_choice = input(
            "\nGenerate educational podcast "
            "from the retrieved content? [y/n]: "
        ).strip().lower()

        if podcast_choice in {
            "y",
            "yes",
        }:

            generate_podcast(
                topic=question,
                retrieved_documents=retrieved_documents,
            )

        else:

            print(
                "\nPodcast generation skipped."
            )

        # ====================================================
        # DONE
        # ====================================================

        print_header(
            "DONE"
        )

        print(
            "Gemini EduRAG pipeline completed successfully."
        )

    except KeyboardInterrupt:

        print(
            "\n\nProcess interrupted by user."
        )

    except Exception as exc:

        print_header(
            "ERROR"
        )

        print(
            f"\n❌ {exc}"
        )

        print(
            "\nDeveloper traceback:"
        )

        traceback.print_exc()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()