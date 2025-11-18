import os
from dotenv import load_dotenv
import streamlit as st
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Fetch key from .env
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("❌ GROQ API Key not found. Please add it to the .env file.")
    st.stop()

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile"
)



# 1️⃣ Role-based Prompt
role_prompt = """
You are an experienced AI Career Advisor with 10+ years of experience helping students and professionals
choose the right career paths, learn in-demand skills, and improve their resumes.
Always respond in a friendly, motivational, and practical tone.
"""

# 2️⃣ Instruction-based Prompt
instruction_prompt = """
Your task is to guide users with clear and realistic career advice.
Focus on areas like:
- Skill development
- Resume writing tips
- Learning resources
- Job interview preparation
Keep your answers concise, relevant, and encouraging.
"""

# 3️⃣ Few-shot Example Prompt
examples_prompt = """
Example 1:
User: I’m a 2nd-year B.Tech student interested in AI. What skills should I focus on?
Assistant: Focus on Python, data structures, statistics, and machine learning basics. Once comfortable,
start learning libraries like TensorFlow or PyTorch and build small projects like sentiment analysis or chatbots.

Example 2:
User: How can I make my resume stand out for internships?
Assistant: Highlight your projects, mention technical skills, and include any certifications or online courses.
Keep it to one page and use action verbs like "developed", "built", "designed".

Example 3:
User: I am not from a top college. Can I still get a job in tech?
Assistant: Absolutely! Focus on strong fundamentals, hands-on projects, and open-source contributions.
Build a solid portfolio on GitHub and stay consistent with learning.
"""


def create_prompt(user_query):
    return f"{role_prompt}\n{instruction_prompt}\n{examples_prompt}\nUser: {user_query}\nAssistant:"


st.set_page_config(page_title="AI Career Advisor", page_icon="💼")

st.title("💼 AI Career Advisor Chatbot")
st.markdown("This chatbot uses **Prompt Engineering** to provide career guidance — no external data sources used.")

user_input = st.text_input("Enter your career-related question:")


if st.button("Get Advice", use_container_width=True):
    if user_input.strip():
        try:
            with st.spinner("Thinking... 🤔"):
                full_prompt = create_prompt(user_input)
                response = llm.invoke(full_prompt)

                # Validate and display response
                if response and response.content.strip():
                    st.success("🎯 Career Advisor's Response:")
                    st.markdown(f"**{response.content.strip()}**")
                else:
                    st.warning("⚠️ The model didn’t return a valid response. Please try rephrasing your question.")

        except Exception as e:
            st.error("❌ Something went wrong while processing your request.")
            st.info("Please check your internet connection or try again later.")
            st.write(f"**Error Details:** {e}")
    else:
        st.warning("⚠️ Please enter a question before submitting.")
