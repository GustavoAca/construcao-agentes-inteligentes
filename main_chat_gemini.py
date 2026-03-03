import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI # Substituir pela biblioteca correta para Gemini
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")  # Alterar para a chave da API do Gemini

modelo = ChatGoogleGenerativeAI(  # Substituir ChatOpenAI por ChatGoogleGenerativeAI
    model="gemini-2.5-flash",  # Modelo Gemini 2.5 Flash
    temperature=0.5, 
    api_key=api_key
)

prompt_sugestao = ChatPromptTemplate.from_messages(
    [
        ("system", "Você é um assistente de viagem especializado em destinos no Brasil. Apresente-se como Sr. Passeios"),
        ("placeholder", "{historico}"),
        ("human", "{query}")
    ]
)

cadeia = prompt_sugestao | modelo | StrOutputParser()

memoria = {}
sessao = "aula_langchain_alura"

def historico_por_sessao(sessao: str):
    if sessao not in memoria:
        memoria[sessao] = InMemoryChatMessageHistory()
    return memoria[sessao]

perguntas = [
    "Quero visitar um lugar no Brasil, famoso por suas praias. Qual cidade você sugere?",
    "Qual melhor época do ano para visitar essa cidade?"
    ]

cadeia_com_memoria = RunnableWithMessageHistory(
    runnable=cadeia,
    get_session_history=historico_por_sessao,
    input_messages_key="query",
    history_messages_key="historico"
)

for uma_pergunta in perguntas:
    resposta = cadeia_com_memoria.invoke(
        {
            "query": uma_pergunta
        },
        config={"session_id": sessao}
    )
    print(f"Usuario: {uma_pergunta}")
    print(f"IA: {resposta} \n")