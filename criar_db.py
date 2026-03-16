from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma # Banco de dados
from langchain_openai import OpenAIEmbeddings 
from dotenv import load_dotenv

load_dotenv()


PASTA_BASE = "base"

def criar_db():
     # carregar documentos
    # Dividir os documentos em pedaços (chunks)
    # Vetorizar os chuks com processos de embenddings
    documentos = carregar_documentos()
    chunks = dividir_chunks(documentos)
    vetorizar_chunks(chunks)
   
def carregar_documentos():
    carregador = PyPDFDirectoryLoader(PASTA_BASE, glob="*.pdf")
    documentos = carregador.load() # Ler todos os documentos pra gente
    return documentos

def dividir_chunks(documentos):
    separador_documentos = RecursiveCharacterTextSplitter(
        chunk_size=2000, # criar sempre em tamanhos pequenos, para dividr em trechos menores
        chunk_overlap=500,
        length_function=len, #Quantos caracteres eu vou permitir estarem sobrepostos em dois chunks diferentes
        add_start_index = True # a partir de qual indice esta começando o chunk
    )
    chunks = separador_documentos.split_documents(documentos)
    print(len(chunks))
    return chunks

def vetorizar_chunks(chunks):
    db = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory="db")
    print("Banco de dados criado")

criar_db()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma.vectorstores import Chroma # Banco de dados
from langchain_openai import OpenAIEmbeddings 
from langchain_chroma.vectorstores import Chroma # Banco de dados
from langchain_community.embeddings import HuggingFaceEmbeddings
from dotenv import load_dotenv

def vetorizar_chunks(chunks):
    db = Chroma.from_documents(chunks, OpenAIEmbeddings(), persist_directory="db")
    print("Banco de dados criado")
def vetorizar_chunks(chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = Chroma.from_documents(chunks, embeddings, persist_directory="db")
    print("Banco de dados criado")

criar_db()
criar_db()