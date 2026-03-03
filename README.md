# Projeto de Estudo de LangChain e Gemini

Este projeto explora diversas técnicas e ferramentas do ecossistema LangChain, com foco na integração com os modelos de linguagem da Google (Gemini).

## Técnicas Utilizadas

### 1. LangChain Expression Language (LCEL)

O coração da composição no LangChain é a **LangChain Expression Language (LCEL)**. A LCEL torna simples a construção de cadeias complexas a partir de componentes básicos, como LLMs, prompts e parsers de saída.

A sintaxe da LCEL é baseada no operador pipe (`|`), que permite "encanar" a saída de um componente para a entrada do próximo. Todos os objetos criados com a LCEL (chamados de `Runnables`) suportam de forma nativa chamadas síncronas (`invoke`), assíncronas (`ainvoke`) e de streaming (`stream`).

Nos exemplos deste projeto, a LCEL é usada para criar as cadeias de processamento de forma clara e concisa.

### 2. Retrieval-Augmented Generation (RAG)

O RAG é uma técnica que aprimora a geração de texto de um LLM, fornecendo-lhe informações de uma base de dados externa. Isso permite que o modelo responda a perguntas sobre dados específicos e recentes, que não estavam presentes em seus dados de treinamento.

**Implementação (`main_rag.py`):**

O arquivo `main_rag.py` demonstra um fluxo completo de RAG:

1.  **Carregamento de Documentos**: Documentos em formato PDF são carregados da pasta `documentos/` utilizando o `PyPDFLoader`.
2.  **Divisão de Texto**: Os documentos são divididos em pedaços menores (chunks) com `RecursiveCharacterTextSplitter`.
3.  **Criação de Embeddings**: `GoogleGenerativeAIEmbeddings` é usado para converter os pedaços de texto em vetores numéricos.
4.  **Armazenamento em Vector Store**: Os embeddings são armazenados em um `FAISS`, um banco de dados vetorial para busca por similaridade.
5.  **Recuperação de Informação**: Um `retriever` é criado a partir do FAISS para buscar os pedaços de texto mais relevantes.
6.  **Geração de Resposta**: Usando a **LCEL**, uma cadeia é criada para passar a pergunta do usuário e o contexto recuperado para o LLM (`ChatGoogleGenerativeAI`), que então gera a resposta.

**Exemplo de Código (`main_rag.py`):**

```python
# ... (inicialização)

# Cria o vector store e o retriever
dados_recuperados = FAISS.from_documents(pedacos, embeddings).as_retriever()

# Define o prompt
prompt_consulta_seguro = ChatPromptTemplate.from_messages(...)

# Define a cadeia usando LCEL
cadeia = prompt_consulta_seguro | modelo | StrOutputParser()

# Executa a consulta
# ...
```

### 3. Chat com Memória

Manter o histórico de uma conversa é essencial para um chatbot. O LangChain oferece ferramentas para gerenciar a memória de forma simples.

**Implementação (`main_chat_gemini.py` e `main_chat.py`):**

Estes arquivos mostram como criar um chatbot com memória:

1.  **Criação da Cadeia com LCEL**: Primeiro, uma cadeia de conversação é criada com a **LCEL**.
2.  **`InMemoryChatMessageHistory`**: É utilizado para armazenar o histórico da conversa de uma sessão.
3.  **`RunnableWithMessageHistory`**: Este *runnable* da LCEL envolve a cadeia principal e se encarrega de salvar as novas interações e carregar o histórico a cada chamada.

**Exemplo de Código (`main_chat_gemini.py`):**

```python
# ... (inicialização)

# Cria a cadeia de conversação com LCEL
cadeia = prompt_sugestao | modelo | StrOutputParser()

# Adiciona o gerenciamento de memória
memoria = {}
def historico_por_sessao(sessao: str):
    # ...
    return memoria[sessao]

cadeia_com_memoria = RunnableWithMessageHistory(
    runnable=cadeia,
    get_session_history=historico_por_sessao,
    # ...
)

# A cada chamada, o histórico é gerenciado automaticamente
# ...
```

### 4. LangGraph: Grafos para Aplicações com LLMs

O LangGraph é uma biblioteca para construir aplicações com LLMs de forma stateful e com múltiplos atores, baseada nos conceitos da LCEL. Ele permite criar fluxos complexos, onde a saída de um passo determina qual passo será executado a seguir.

**Implementação (`main_langgraph.py`):**

O arquivo `main_langgraph.py` implementa um agente de viagens que roteia a pergunta do usuário para um de dois especialistas.

1.  **Definição do Estado**: Um `TypedDict` (`Estado`) define a estrutura de dados que flui pelo grafo.
2.  **Nós (Nodes)**: Cada passo é um "nó" (uma função ou um `Runnable` da LCEL).
3.  **Roteador (Router)**: O nó roteador usa uma cadeia LCEL com a capacidade de *structured output* do LLM para decidir o próximo passo.
4.  **Arestas Condicionais (Conditional Edges)**: A conexão entre o roteador e os especialistas é feita com uma aresta condicional.
5.  **Construção e Compilação do Grafo**: O `StateGraph` é usado para construir o grafo, que é então compilado em uma aplicação executável (um `Runnable` da LCEL).

**Exemplo de Código (`main_langgraph.py`):**

```python
# ... (definição do estado, dos nós e das cadeias LCEL)

grafo = StateGraph(Estado)

# Adiciona os nós e as arestas
grafo.add_node("rotear", no_roteador) 
# ...
grafo.add_edge(START, "rotear")
grafo.add_conditional_edges("rotear", escolher_no)
# ...

# Compila o grafo em um Runnable LCEL
app = grafo.compile()
resposta = await app.ainvoke({"query": "Quero visitar um lugar com praias bonitas."})
print(resposta)
```

## Como Executar o Projeto

1.  **Clone o repositório:**
    ```bash
    git clone <url-do-repositorio>
    cd <nome-do-repositorio>
    ```

2.  **Instale as dependências:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure suas chaves de API:**
    *   Crie um arquivo chamado `.env` na raiz do projeto.
    *   Adicione sua chave da API do Gemini ao arquivo `.env`:
        ```
        GEMINI_API_KEY="sua-chave-aqui"
        ```

4.  **Execute um dos arquivos Python:**
    ```bash
    python main_rag.py
    ```
    ou
    ```bash
    python main_chat_gemini.py
    ```
    ou
    ```bash
    python main_langgraph.py
    ```