import streamlit as st
import requests
import uuid
import os

# Read dynamic API endpoint target from env. Fallback to standard local execution.
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.title("Logistics Document Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "document_uploaded" not in st.session_state:
    st.session_state.document_uploaded = False
if "session_id" not in st.session_state:
    # Unique identifier per browser session instance
    st.session_state.session_id = str(uuid.uuid4())
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

for message in st.session_state.messages:
    avatar = "👤" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])     
        if message["role"] == "assistant" and "confidence" in message:
            with st.expander("View Details"):
                st.metric(label="Confidence Score", value=message["confidence"])

with st.sidebar:
    st.header("Logistics Document Chatbot")
    upload_file = st.file_uploader("Upload a document", type=["pdf", "txt"], key=st.session_state.uploader_key)
    if upload_file is not None:
        if st.session_state.get("uploaded_filename") != upload_file.name:
            # Send to FastAPI backend
            files = {"file": upload_file}
            data = {"session_id": st.session_state.session_id}
            with st.spinner("Uploading document..."):
                upload_response = requests.post(f"{BACKEND_URL}/api/upload", files=files, data=data)
            
            if upload_response.status_code == 200:
                st.toast("Document uploaded successfully!", icon="🎉")
                st.session_state.document_uploaded = True
                st.session_state.uploaded_filename = upload_file.name
                st.session_state.extracted_entities = None
            else:
                st.error(f"Error uploading document: {upload_response.text}")
                st.session_state.document_uploaded = False
                st.session_state.uploaded_filename = None
    else:
        st.session_state.document_uploaded = False
        st.session_state.uploaded_filename = None
        st.session_state.extracted_entities = None

    st.divider()
    st.header("Entity Extraction")
    if not st.session_state.document_uploaded:
        st.info("Upload a document first to extract entities.")
    else:
        if st.button("Extract Entities"):
            with st.spinner("Analyzing document..."):
                extract_res = requests.post(f"{BACKEND_URL}/api/extract", json={"filename": st.session_state.uploaded_filename})
            if extract_res.status_code == 200:
                st.toast("Extraction complete!", icon="✅")
                st.session_state.extracted_entities = extract_res.json()
            else:
                st.error("Extraction failed.")
                
        if st.session_state.get("extracted_entities"):
            with st.expander("View Extracted Data", expanded=True):
                st.json(st.session_state.extracted_entities)

    st.divider()
    st.header("Session Management")
    if st.button("End Session & Clear Database", type="primary"):
        with st.spinner("Purging vector chunks from Supabase..."):
            requests.post(f"{BACKEND_URL}/api/cleanup", json={"session_id": st.session_state.session_id})
        
        # Reset entire application state
        st.session_state.document_uploaded = False
        st.session_state.uploaded_filename = None
        st.session_state.extracted_entities = None
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4()) # Generate fresh session
        st.session_state.uploader_key += 1 # Force clear the file uploader widget
        st.rerun()



# Accept user input
if user_query := st.chat_input("How can I help you?", disabled=not st.session_state.document_uploaded):
    # Display user message in chat message container
    st.chat_message("user", avatar="👤").markdown(user_query)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.spinner("Thinking..."):
        response = requests.post(f"{BACKEND_URL}/api/ask", json={"filename": st.session_state.uploaded_filename, "question": user_query, "chat_history": st.session_state.messages})
    if response.status_code == 200:
        result = response.json()
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(result["answer"])
            with st.expander("View Details"):
                st.metric(label="Confidence Score", value=result["confidence"])
            # Add assistant response to chat history
            st.session_state.messages.append({
                "role": "assistant", 
                "content": result["answer"],
                "confidence": result["confidence"]
            })
    else:
        st.error(f"Error asking question: {response.text}")
    # Display assistant response in chat message container
    
# Clear chat history
if st.button("Clear chat history"):
    st.session_state.messages = []


