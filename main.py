import streamlit as st
import os
import pickle
import time
import langchain
import getpass
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQAWithSourcesChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import UnstructuredURLLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS
from dotenv import load_dotenv
import shutil

# Load environment variables
load_dotenv()

# Title of the app
st.title("News Research Assistant")
urls = []

main_placeholder = st.empty()
st.sidebar.title('News Article Urls')
google_api_key = os.getenv("GOOGLE_API_KEY")

# Get URLs from user input
for i in range(5):
    url = st.sidebar.text_input(f'URL{i+1}')
    urls.append(url)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",  # or "gemini-pro"
    google_api_key=google_api_key,
    temperature=0.7
)

process_url_clicked = st.sidebar.button('Process URLs')
filepath = "vectorstore.index"

if process_url_clicked:
    loader = UnstructuredURLLoader(urls=urls)
    main_placeholder.text('Data Loading Successfully...')
    
    # Load documents
    data = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        separators=['\n\n', '\n', '.', ',']
    )
    main_placeholder.text('Data Splitted Successfully...')
    
    # Split documents into chunks
    docs = text_splitter.split_documents(data)

    # Set API key from environment variable
    os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")

    # Create embeddings
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    
    # Create FAISS vector store
    vectorstore_google = FAISS.from_documents(docs, embeddings)
    
    main_placeholder.text('Data Embedding done Successfully...')
    
    # Define filepath for saving the vectorstore
    filepath = "vectorstore.index"  # Example path, modify as needed
    
    if os.path.exists(filepath):
        shutil.rmtree(filepath)  # Remove existing vectorstore if it exists
    
    # Save the FAISS vector store to the specified path
    vectorstore_google.save_local(filepath)
    main_placeholder.text(f'Vectorstore saved successfully to {filepath}')

query=main_placeholder.text_input("Enter your Question")



# Assuming 'filepath' is the path to the folder containing index.faiss and index.pkl
filepath = "vectorstore.index"
embeddings=GoogleGenerativeAIEmbeddings(model="models/embedding-001")

if query:
    if os.path.exists(filepath):
        # Load the FAISS index from the directory
        vectorstore = FAISS.load_local(filepath, embeddings, allow_dangerous_deserialization=True)
        
        # Create the retriever from the vectorstore
        retriever = vectorstore.as_retriever(search_kwargs={'k': 1})
        
        # Create the QA chain
        chain = RetrievalQAWithSourcesChain.from_llm(llm=llm, retriever=retriever)
        
        # Run the query
        result = chain({"question": query}, return_only_outputs=True)
        
        # Display the result
        st.header("Answer")
        st.subheader(result['answer'])



