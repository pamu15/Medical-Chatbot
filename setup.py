

import argparse
import os
import sys
from extract import process_pdf
from embeddings import build_and_save_embeddings


def main():
    parser = argparse.ArgumentParser(description="Setup Medical Chatbot - Process PDF")
    parser.add_argument(
        "--pdf",
        type=str,
        default="data/medical_book.pdf",
        help="Path to your medical PDF book"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Words per chunk (default: 500)"
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=100,
        help="Overlap words between chunks (default: 100)"
    )
    args = parser.parse_args()

    # Check PDF exists
    if not os.path.exists(args.pdf):
        print(f"\nERROR: PDF not found at '{args.pdf}'")
        print("Please put your medical PDF book inside the 'data/' folder")
        print("and rename it to 'medical_book.pdf'")
        print(f"\nOr run: python setup.py --pdf path/to/your/book.pdf")
        sys.exit(1)

    print("=" * 50)
    print("Medical Chatbot Setup")
    print("=" * 50)

    # Step 1: Extract and chunk
    print("\nStep 1: Extracting and chunking PDF...")
    chunks = process_pdf(args.pdf, args.chunk_size, args.overlap)
    print(f"Created {len(chunks)} chunks")

    # Step 2: Create embeddings
    print("\nStep 2: Creating embeddings (this may take a few minutes)...")
    build_and_save_embeddings(chunks)

    print("\n" + "=" * 50)
    print("Setup complete!")
    print("Now run: streamlit run app.py")
    print("=" * 50)


if __name__ == "__main__":
    main()