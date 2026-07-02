import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# =======================
# Load Environment Variables
# =======================
load_dotenv()

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "")

# =======================
# Page Config
# =======================
st.set_page_config(
    page_title="Gemma AI Assistant",
    page_icon="🤖",
    layout="wide",
)

# =======================
# Custom CSS
# =======================
st.markdown("""
<style>

.main{
    background-color:#0E1117;
}

h1{
    text-align:center;
    color:#4CAF50;
}

.stTextInput>div>div>input{
    border-radius:12px;
    border:2px solid #4CAF50;
    padding:12px;
}

.response-box{
    background:#262730;
    padding:20px;
    border-radius:15px;
    border-left:6px solid #4CAF50;
    margin-top:15px;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:50px;
}

</style>
""", unsafe_allow_html=True)

# =======================
# Sidebar
# =======================
with st.sidebar:
    st.title("🤖 Gemma AI")
    st.markdown("---")
    st.write("### Model")
    st.success("gemma:2b")

    st.markdown("---")

    st.write("### Features")
    st.write("✅ LangChain")
    st.write("✅ Ollama")
    st.write("✅ Streamlit")
    st.write("✅ Local LLM")

    st.markdown("---")

    if st.button("🗑 Clear Chat"):
        st.session_state.messages = []

# =======================
# Prompt
# =======================
prompt = ChatPromptTemplate.from_messages(
    [
        ("system",
         "You are a helpful AI assistant. Give accurate and concise answers."),
        ("user",
         "Question: {question}")
    ]
)

llm = Ollama(model="gemma:2b")
parser = StrOutputParser()
chain = prompt | llm | parser

# =======================
# Title
# =======================
st.markdown(
    "<h1>🤖 Gemma AI Assistant</h1>",
    unsafe_allow_html=True,
)

st.caption("Powered by LangChain + Ollama + Streamlit")

# =======================
# Chat History
# =======================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# =======================
# User Input
# =======================
user_input = st.chat_input("Ask anything...")

if user_input:

    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = chain.invoke(
                {"question": user_input}
            )

            st.markdown(
                f"""
                <div class="response-box">
                {response}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )

st.markdown(
    "<div class='footer'>Built with ❤️ using Streamlit + LangChain + Ollama</div>",
    unsafe_allow_html=True,
)