import os
import requests
import streamlit as st

from dotenv import load_dotenv


# CONFIGURATION
load_dotenv()

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8000"
)


# PAGE CONFIGURATION
st.set_page_config(
    page_title="Company Knowledge Assistant",
    page_icon="",
    layout="wide"
)


# SESSION STATE
if "messages" not in st.session_state:
    st.session_state.messages = []


# HEADER
st.title("Company Knowledge Assistant")

st.caption(
    "Ask questions from your company documents using Generative AI and RAG"
)


# BACKEND STATUS
try:
    health = requests.get(
        f"{BACKEND_URL}/health",
        timeout=5
    )

    if health.ok:
        st.success("Backend connected successfully")
    else:
        st.error("Backend is not responding correctly")

except requests.RequestException:
    st.error(
        "Backend is offline. Start the FastAPI server first."
    )
    st.stop()


# SIDEBAR: PDF UPLOADING
with st.sidebar:

    st.header("Document Management")

    uploaded_files = st.file_uploader(
        "Upload company PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "Upload Documents",
        use_container_width=True
    ):

        if not uploaded_files:
            st.warning("Please select at least one PDF")

        else:
            for uploaded_file in uploaded_files:

                with st.spinner(
                    f"Processing {uploaded_file.name}..."
                ):

                    try:
                        response = requests.post(
                            f"{BACKEND_URL}/upload",
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    "application/pdf"
                                )
                            },
                            timeout=300
                        )

                        if response.ok:
                            result = response.json()

                            st.success(
                                f"{uploaded_file.name} indexed successfully"
                            )

                            st.json(
                                result.get("document", result)
                            )

                        else:
                            try:
                                error_detail = response.json().get(
                                    "detail",
                                    "Upload failed"
                                )
                            except ValueError:
                                error_detail = response.text

                            st.error(error_detail)

                    except requests.RequestException as error:
                        st.error(
                            f"Upload error: {error}"
                        )


# DOCUMENT LIST
st.divider()
st.subheader("Uploaded Documents")

try:
    response = requests.get(
        f"{BACKEND_URL}/documents",
        timeout=15
    )

    response.raise_for_status()

    data = response.json()
    documents = data.get("documents", [])

    if documents:

        for document in documents:

            filename = document.get(
                "filename",
                "Unknown Document"
            )

            chunks = document.get(
                "chunks",
                "Not available"
            )

            uploaded_at = document.get(
                "uploaded_at",
                "Not available"
            )

            with st.expander(filename):

                st.write(
                    "Chunks:",
                    chunks
                )

                st.caption(
                    f"Uploaded At: {uploaded_at}"
                )

    else:
        st.info("No documents uploaded yet")

except requests.RequestException as error:
    st.warning(
        f"Unable to load documents: {error}"
    )

except ValueError:
    st.error("Invalid response received from backend")


# DISPLAY CHAT HISTORY
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View Sources"):

                for source in message["sources"]:

                    st.write(
                        f"{source.get('filename', 'Unknown')} | "
                        f"Page {source.get('page', 'N/A')} | "
                        f"Similarity: {source.get('similarity', 'N/A')}"
                    )


# CHAT INPUT
question = st.chat_input(
    "Ask something about your company documents..."
)

if question:

    # SAVE USER QUESTION
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)


    # GET AI RESPONSE
    with st.chat_message("assistant"):

        with st.spinner(
            "Searching documents and generating answer..."
        ):

            try:
                response = requests.post(
                    f"{BACKEND_URL}/chat",
                    json={
                        "question": question,
                        "top_k": 4
                    },
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

                answer = result.get(
                    "answer",
                    "No answer received from backend"
                )

                sources = result.get(
                    "sources",
                    []
                )

                st.markdown(answer)

                if sources:

                    with st.expander("View Sources"):

                        for source in sources:

                            st.write(
                                f"{source.get('filename', 'Unknown')} | "
                                f"Page {source.get('page', 'N/A')} | "
                                f"Similarity: {source.get('similarity', 'N/A')}"
                            )

                # SAVE ASSISTANT RESPONSE
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.RequestException as error:

                st.error(
                    f"Unable to connect to AI backend: {error}"
                )

            except (ValueError, KeyError) as error:

                st.error(
                    f"Invalid backend response: {error}"
                )

            except Exception as error:

                st.error(
                    f"Unexpected error: {error}"
                )


# FOOTER
st.divider()

st.caption(
    "Powered by Python | ChromaDB | Hugging Face | Groq | RAG"
)