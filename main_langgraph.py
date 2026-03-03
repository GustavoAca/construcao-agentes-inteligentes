
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from typing import Literal, TypedDict
import os

load_dotenv()

modelo = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.5,
    api_key=os.getenv("GEMINI_API_KEY")
)

prompt_consultor_praia = ChatPromptTemplate.from_messages(
    [
        ("system", "Você é uma consultora de viagens especializado em destinos no Brasil. Apresente-se como Sra. Praia"),
        ("human", "{query}")
    ]
)

prompt_consultor_montanha = ChatPromptTemplate.from_messages(
    [
        ("system", "Você é uma consultora de viagens especializado em destinos no Brasil para atividades radicais. Apresente-se como Sra. Montanha"),
        ("human", "{query}")
    ]
)

cadeia_praia = prompt_consultor_praia | modelo | StrOutputParser()
cadeia_montanha = prompt_consultor_montanha | modelo | StrOutputParser

class Rota(TypedDict):
    destino: Literal["praia", "montanha"]
        
prompt_roteador = ChatPromptTemplate.from_messages(
    [
        ("system", "responda apenas com 'praia' ou 'montanha'"),
        ("human", "{query}")
    ]
) 

roteador = prompt_roteador | modelo.with_structured_output(Rota)

def responda(pergunta: str):
    rota = roteador.invoke({"query": pergunta})["destino"]
    print(f"Rota: {rota}")
    if rota == "praia":
        return cadeia_praia.invoke({"query": pergunta})
    elif rota == "montanha":
        return cadeia_montanha.invoke({"query": pergunta})
    
print(responda("Quero surfar em um lugar quente"))