import os
import sys
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM  # Versão moderna que você configurou

def inicializar_pipeline():
    print("[1/4] Definindo texto base...")
    texto_base = """
    Inteligência Artificial (IA) é um campo da ciência da computação dedicado a criar sistemas capazes de realizar tarefas que normalmente exigiriam inteligência humana. 
    Dentro da IA, as Redes Neurais Artificiais (RNAs) são modelos computacionais inspirados na estrutura do cérebro humano. Elas consistem em neurônios artificiais interconectados organizados em camadas: a camada de entrada, as camadas ocultas e a camada de saída.
    O aprendizado profundo (Deep Learning) utiliza redes neurais com muitas camadas ocultas para reconhecer padrões complexos em dados como imagens, sons e textos.
    O processo de ajuste dos pesos dos neurônios para reduzir os erros nas previsões é chamado de retropropagação (Backpropagation), que é a base do treinamento dessas redes.
    """

    print("[2/4] Dividindo o texto em chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=30,
        length_function=len
    )
    chunks = text_splitter.create_documents([texto_base])

    print("[3/4] Carregando modelo de Embeddings e criando banco FAISS...")
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    db = FAISS.from_documents(chunks, embeddings)
    retriever = db.as_retriever(search_kwargs={"k": 2})

    print("[4/4] Conectando à LLM (Ollama) e estruturando o Prompt...")
    # Certifique-se de usar o nome do modelo correto que você baixou (ex: llama3, llama3.2, etc)
    llm = OllamaLLM(model="llama3") 

    system_prompt = (
        "Você é um assistente prestativo. Use estritamente os seguintes pedaços de contexto "
        "recuperados para responder à pergunta do usuário. Se não souber a resposta, diga que não sabe.\n\n"
        "Contexto:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    print("\n🚀 Pipeline RAG pronto para uso!")
    return rag_chain # <--- Garante que a chain seja enviada para o main()

def main():
    try:
        rag_chain = inicializar_pipeline()
        
        print("\n" + "="*50)
        print("🤖 ASSISTENTE RAG - INTELIGÊNCIA ARTIFICIAL")
        print("Digite sua pergunta ou 'sair' para encerrar.")
        print("="*50)

        while True:
            pergunta = input("\nVocê: ")
            
            if pergunta.strip().lower() == 'sair':
                print("Encerrando o assistente. Até logo!")
                break
                
            if not pergunta.strip():
                continue

            print("Pensando e buscando no banco vetorial...")
            
            # Agora o rag_chain não será None e o .invoke() funcionará!
            resposta = rag_chain.invoke({"input": pergunta})
            
            print(f"\nIA: {resposta['answer']}")
            
            print("\n[Fontes consultadas no FAISS]:")
            for i, doc in enumerate(resposta["context"], 1):
                print(f"  {i}. {doc.page_content.strip()}")
                
    except Exception as e:
        print(f"\n❌ Ocorreu um erro no loop principal: {e}")

if __name__ == "__main__":
    main()