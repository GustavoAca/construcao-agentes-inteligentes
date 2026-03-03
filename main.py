from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain.globals import set_debug
import os

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

class Destino(BaseModel):
    cidade: str = Field("Cidade sugerida para viajar")
    motivo: str = Field("Motivo para viajar para essa cidade")
    
class Restaurante(BaseModel):
    cidade: str = Field("Cidade onde o restaurante está localizado")
    restaurantes:str = Field("Lista de restaurantes recomendados para visitar")

parseador_destino = JsonOutputParser(pydantic_object=Destino)
parseador_restaurante = JsonOutputParser(pydantic_object=Restaurante)

prompt_cidade = PromptTemplate(
    template ="""
            Sugira uma cidade dado o meu interesse por {interesse}.
            {formato_de_saida}
            """,
            input_variables=["interesse"],
            partial_variables={"formato_de_saida": parseador_destino.get_format_instructions()}
)

prompt_restaurante = PromptTemplate(
    template ="""
            Sugira restaurantes para visitar em {cidade}.
            {formato_de_saida}
            """,
            partial_variables={"formato_de_saida": parseador_restaurante.get_format_instructions()}
)

prompt_cultura = PromptTemplate(
    template ="""
            Sugira pontos turísticos para visitar em {cidade}.
            {formato_de_saida}
            """
)

modelo = ChatOpenAI(model="gpt-3.5-turbo",
                    temperature=0.5,
                    api_key=api_key
                )

cadeia_1 = prompt_cidade | modelo | parseador_destino
cadeia_2 = prompt_restaurante | modelo | parseador_restaurante
cadeia_3 = prompt_cultura | modelo | StrOutputParser()

cadeia = (cadeia_1 | cadeia_2 | cadeia_3)

resposta = cadeia.invoke(
    {
        "interesse": "praias"
    }
)

print(resposta)