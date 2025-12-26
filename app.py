import streamlit as st
import zipfile
import pdfplumber
import docx
import pandas as pd
import io
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# -------------------- ENV --------------------
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("gemini")

# -------------------- DATA FORMAT --------------------
class DataFormat(BaseModel):
    summary: str = Field(description="Short professional summary")
    experience: int = Field(
        description="Total years of professional experience as a number. If no experience, return 0."
    )
    skills: List[str] = Field(description="List of skills")
    links: List[str] = Field(description="Links such as GitHub, LinkedIn, portfolio")

# -------------------- LLM --------------------
model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

fm = model.with_structured_output(DataFormat)

# -------------------- HELPERS --------------------
def extract_text_from_pdf(file_bytes):
    text = ""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text()
    return text


def extract_text_from_docx(file_bytes):
    doc = docx.Document(io.BytesIO(file_bytes))
    return "\n".join([p.text for p in doc.paragraphs])


def parse_resume_with_llm(text):
    prompt = PromptTemplate(
        template="""
You are a resume parser.

Rules:
- Experience must be a NUMBER (years only)
- If the candidate has NO professional experience, return 0
- Ignore internships, training, or academic projects
- Do NOT return text for experience

Extract the following fields:
1. Summary
2. Total years of experience (number only)
3. Skills (as a list)
4. Links (GitHub, LinkedIn, Portfolio, etc.)

Resume Text:
{text}
""",
        input_variables=["text"]
    )

    chain = prompt | fm
    return chain.invoke({"text": text})

# -------------------- UI --------------------
st.set_page_config(page_title="Bulk Resume Parser (LangChain)", layout="centered")
st.title("📄 Bulk Resume Parser → CSV (LangChain)")

uploaded_zip = st.file_uploader("Upload ZIP file containing resumes", type="zip")

if uploaded_zip:
    all_resumes = []

    with zipfile.ZipFile(uploaded_zip, "r") as z:
        for file_name in z.namelist():

            if file_name.endswith((".pdf", ".docx")):
                file_bytes = z.read(file_name)

                if file_name.endswith(".pdf"):
                    resume_text = extract_text_from_pdf(file_bytes)
                else:
                    resume_text = extract_text_from_docx(file_bytes)

                if resume_text.strip():
                    result = parse_resume_with_llm(resume_text)

                    resume_dict = {
                        "resume_name": file_name,
                        "summary": result.summary,
                        "experience_years": result.experience,
                        "skills": ", ".join(result.skills),
                        "links": ", ".join(result.links)
                    }

                    all_resumes.append(resume_dict)

    df = pd.DataFrame(all_resumes)

    st.success(f"✅ Parsed {len(df)} resumes")
    st.dataframe(df)

    # -------------------- DOWNLOAD --------------------
    csv_buffer = io.StringIO()
    df.to_csv(csv_buffer, index=False)

    st.download_button(
        label="⬇️ Download CSV",
        data=csv_buffer.getvalue(),
        file_name="parsed_resumes.csv",
        mime="text/csv"
    )
