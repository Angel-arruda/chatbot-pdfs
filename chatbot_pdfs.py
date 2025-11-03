import os
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFaceHub
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

# Caminho da pasta com os PDFs
PASTA_INPUTS = "inputs"

def carregar_pdfs(pasta):
    texto = ""
    for arquivo in os.listdir(pasta):
        if arquivo.endswith(".pdf"):
            with fitz.open(os.path.join(pasta, arquivo)) as pdf:
                for pagina in pdf:
                    texto += pagina.get_text()
    return texto

print("📂 Lendo arquivos PDF...")
texto_pdf = carregar_pdfs(PASTA_INPUTS)

if not texto_pdf.strip():
    print("⚠️ Nenhum texto encontrado. Verifique se há PDFs válidos na pasta 'inputs'.")
    exit()

# Divide o texto em partes menores
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
partes_texto = splitter.split_text(texto_pdf)

# Cria embeddings
print("🧠 Gerando embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_texts(partes_texto, embeddings)

# Cria modelo de linguagem (usa modelo gratuito do Hugging Face)
llm = HuggingFaceHub(repo_id="google/flan-t5-base", model_kwargs={"temperature": 0.3, "max_length": 512})

# Memória para histórico da conversa
memoria = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Configura o chatbot
chat = ConversationalRetrievalChain.from_llm(llm, retriever=db.as_retriever(), memory=memoria)

print("\n🤖 Chatbot pronto! Digite 'sair' para encerrar.\n")

while True:
    pergunta = input("Você: ")
    if pergunta.lower() in ["sair", "exit", "quit"]:
        print("Encerrando chatbot...")
        break
    resposta = chat.run(pergunta)
    print(f"Chatbot: {resposta}\n")
