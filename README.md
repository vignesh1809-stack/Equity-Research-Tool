# Equity Research Tool

A Streamlit-based News Research Assistant that leverages Google Generative AI (Gemini) and LangChain to analyze news articles and answer questions based on the content. The application uses FAISS vector store for efficient document retrieval and semantic search.

## Features

- **URL-based Content Loading**: Input up to 3 news article URLs for analysis
- **Intelligent Document Processing**: Automatically loads, splits, and processes articles using LangChain
- **Vector-based Search**: Uses FAISS vector store with Google Generative AI embeddings for semantic search
- **Question-Answering**: Ask questions about the loaded articles and get accurate answers with source references
- **Persistent Storage**: Saves vector embeddings locally for faster subsequent queries

## Technologies Used

- **Streamlit**: Web application framework for the user interface
- **LangChain**: Framework for building LLM-powered applications
- **Google Generative AI (Gemini)**: Large language model and embeddings
- **FAISS**: Vector database for efficient similarity search
- **Unstructured**: Document loader for extracting content from URLs

## Prerequisites

- Python 3.8 or higher
- Google API Key for Generative AI (Gemini)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Equity-Research-Tool
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install required dependencies:
```bash
pip install streamlit langchain langchain-google-genai faiss-cpu python-dotenv unstructured
```

## Configuration

1. Create a `.env` file in the root directory:
```bash
touch .env
```

2. Add your Google API Key to the `.env` file:
```
GOOGLE_API_KEY=your_google_api_key_here
```

You can obtain a Google API Key from the [Google AI Studio](https://makersuite.google.com/app/apikey).

## Usage

1. Start the Streamlit application:
```bash
streamlit run main.py
```

2. The application will open in your default web browser.

3. **Step 1 - Load Articles**:
   - Enter up to 3 news article URLs in the sidebar
   - Click the "Process URLs" button
   - Wait for the processing to complete (data loading, splitting, and embedding)

4. **Step 2 - Ask Questions**:
   - Enter your question in the text input field
   - The application will search through the loaded articles and provide an answer with source references

## Project Structure

```
Equity-Research-Tool/
├── main.py                 # Main application file
├── .env                    # Environment variables (create this file)
├── vectorstore.index/      # FAISS vector store (created after processing URLs)
└── README.md              # This file
```

## How It Works

1. **Document Loading**: The application uses `UnstructuredURLLoader` to fetch and extract content from the provided URLs.

2. **Text Splitting**: Documents are split into smaller chunks using `RecursiveCharacterTextSplitter` for efficient processing.

3. **Embedding Generation**: Text chunks are converted to vector embeddings using Google Generative AI's embedding model.

4. **Vector Storage**: Embeddings are stored in a FAISS vector store for fast similarity search.

5. **Query Processing**: When a question is asked, the system:
   - Converts the question to an embedding
   - Searches for the most relevant document chunks
   - Uses the LLM to generate an answer based on the retrieved context

## Notes

- The vector store is saved locally as `vectorstore.index/` after processing URLs
- If you process new URLs, the existing vector store will be replaced
- The application uses `gemini-1.5-flash` model by default (can be changed in the code)
- Make sure your Google API Key has access to the Generative AI API

## Troubleshooting

- **API Key Issues**: Ensure your `.env` file is in the root directory and contains a valid `GOOGLE_API_KEY`
- **URL Loading Errors**: Some URLs may not be accessible or may require authentication
- **Memory Issues**: Large documents may require more memory; consider reducing chunk size if needed

## License

This project is open source and available for personal and educational use.

## Contributing

Contributions, issues, and feature requests are welcome!
