import streamlit as st
from functions import setup_rag_system
from functions import stream_response
import re
from datetime import datetime

# =====================================
# STYLING AND THEME SETUP
# =====================================
def set_red_black_theme():
    st.markdown("""
    <style>                    

    :root {
        --primary: #FF0000;
        --background: #000000;
        --secondary-background: #1A1A1A;
        --text: #FFFFFF;
    }
    
    .stApp {
        background-color: var(--background);
        color: var(--text);
    }
    
    .stTextInput>div>div>input {
        color: white !important;
        background-color: var(--secondary-background) !important;
        border: 1px solid var(--primary) !important;
    }
    
    .stButton>button {
        background-color: var(--primary) !important;
        color: black !important;
        font-weight: bold !important;
        border: none !important;
    }
    
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
        color: var(--primary) !important;
    }
    
    .car-card {
        background-color: var(--secondary-background);
        border-left: 4px solid var(--primary);
        padding: 1rem;
        margin: 1rem 0;
        border-radius: 0 8px 8px 0;
    }
    
    .car-card h4 {
        margin-top: 0;
        color: var(--primary) !important;
    }
    
    .car-card p {
        margin: 0.5rem 0;
    }
    
    .car-card a {
        color: var(--primary) !important;
        text-decoration: none;
        font-weight: bold;
    }
    
    .car-card a:hover {
        text-decoration: underline;
    }
    
    footer {
        position: fixed;
        bottom: 0;
        left: 0;
        right: 0;
        text-align: center;
        padding: 1rem;
        background-color: var(--secondary-background);
        border-top: 1px solid var(--primary);
        z-index: 100;
    }
    
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 120px !important;
    }
    
    /* Chat message styling */
    [data-testid="stChatMessage"] {
        padding: 12px;
        border-radius: 8px;
        max-width: 80%;
        word-wrap: break-word;
    }
    
    [data-testid="stChatMessage"] > div:first-child {
        align-items: flex-start !important;
    }
    
    /* User message styling */
    [data-testid="stChatMessage"]:has([alt="user"]) {
        margin-left: auto;
        background-color: var(--secondary-background);
        border: 1px solid var(--primary);
    }
    
    /* Bot message styling */
    [data-testid="stChatMessage"]:has([alt="assistant"]) {
        margin-right: auto;
        background-color: #2A2A2A;
    }
    
    /* Avatar styling */
    [data-testid="stChatMessage"] img {
        border-radius: 50%;
        border: 2px solid var(--primary);
    }
    
    /* Chat input styling */
    .stChatInput {
        position: fixed;
        bottom: 60px;
        left: 0;
        right: 0;
        padding: 1rem;
        background-color: var(--background);
        z-index: 101;
    }
    
    .stChatInput > div {
        max-width: 800px;
        margin: 0 auto;
    }
    
    /* Scrollable chat area */
    .chat-area {
        max-height: calc(100vh - 300px);
        overflow-y: auto;
        padding-right: 10px;
    }
    </style>
                
    
    """, unsafe_allow_html=True)

# =====================================
# LISTING PARSER
# =====================================
def parse_listing(listing_text):
    """Parse individual car listings with proper link handling"""
    # Extract natural text before and after listings
    intro = listing_text.split('[CAR]')[0].strip()
    outro = listing_text.split('[/CAR]')[-1].strip()
    
    # Extract all car listings
    cards = []
    card_pattern = r'\[CAR\](.*?)\[/CAR\]'
    for match in re.finditer(card_pattern, listing_text, re.DOTALL):
        card_content = match.group(1).strip()
        lines = [line.strip() for line in card_content.split('\n') if line.strip()]
        
        if len(lines) >= 2:
            # Parse title line (Make Model Year — Price — Mileage)
            title_parts = lines[0].split('—')
            title = title_parts[0].strip() if len(title_parts) > 0 else "No Title"
            price = title_parts[1].strip() if len(title_parts) > 1 else "Price not available"
            mileage = title_parts[2].strip() if len(title_parts) > 2 else "Mileage not specified"
            
            # Parse link line
            link = None
            if len(lines) > 1 and lines[1].startswith('Link:'):
                link = lines[1][5:].strip()
            
            cards.append({
                "title": title,
                "price": price,
                "mileage": mileage,
                "link": link
            })
    
    return {
        "intro": intro,
        "outro": outro,
        "listings": cards
    }

def display_message(role, content, is_listing=False):
    timestamp = datetime.now().strftime("%H:%M")
    if role == "user":
        with st.chat_message("user"):
            st.markdown(content)
            st.caption(timestamp)
    else:
        with st.chat_message("assistant"):
            st.markdown(content)
            st.caption(timestamp)

#Stream chunks from the RAG chain and display each one in real-time using the provided write function               
# def stream_to_ui(rag, query, history, write_fn):
#     for chunk in stream_response(rag, query, history):
#         write_fn(chunk)

def stream_to_ui(rag, query, history, write_fn):
    buffer = ""
    for chunk in stream_response(rag, query, history):
        buffer += chunk
        # Only write when we have complete CAR blocks or meaningful chunks
        if '[CAR]' in buffer and '[/CAR]' in buffer:
            write_fn(buffer)
            buffer = ""
        elif len(chunk) > 20:  # For non-CAR content
            write_fn(buffer)
            buffer = ""
    if buffer:  # Flush any remaining content
        write_fn(buffer)


# =====================================
# MAIN APP
# =====================================
def main():
    set_red_black_theme()
    
    
    # Initialize RAG system
    if 'rag' not in st.session_state:
        with st.spinner('🚗 Starting your car finder engine...'):
            st.session_state.rag = setup_rag_system()
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        # Add welcome message
        st.session_state.messages.append({
            "role": "assistant",
            "content": "🚘 Welcome to AutoMate AI! I can help you find your dream car. Tell me what you're looking for (Brand, Model, Year, Budget, etc.)",
            "is_listing": False
        })
    
    # Header
    st.title("🚘 AutoMate AI")
    st.markdown("### <span style='color:red'>Your Personal Car Finder Assistant</span>", unsafe_allow_html=True)
    
    # Create scrollable chat area
    with st.container():
        # Display chat messages
        for message in st.session_state.messages:
            display_message(message["role"], message["content"], message.get("is_listing", False))
    
    # Footer
    st.markdown("""
    <footer>
        <p>🚗 Powered by AutoMate AI | <span style='color:red'>Red-Hot Car Finds</span> 🔥</p>
    </footer>
    """, unsafe_allow_html=True)
    
    # Chat input
    user_query = st.chat_input("Describe your perfect car (Brand, Model, Year, etc):")
    
    # Handle user input
    # Update the handle user input section in main():
    if user_query:
        # Add user message to chat history
        st.session_state.messages.append({
            "role": "user",
            "content": user_query,
            "is_listing": False
        })
        
        # Display user message immediately
        display_message("user", user_query)
        
        # Generate bot response
        with st.spinner(''):
            # Build chat history as a plain string
            chat_history = ""
            for message in st.session_state.messages:
                if message["role"] in ["user", "assistant"]:
                    chat_history += f"{message['role'].capitalize()}: {message['content']}\n"

            # Pass both query and history to the RAG chain
            with st.chat_message("assistant"):
                response_container = st.empty()  # This will update with each new chunk
                partial_response = ""

                def write_chunk(chunk):
                    nonlocal partial_response
                    partial_response += chunk
                    response_container.markdown(partial_response)

                

                # Stream the response in real-time
                stream_to_ui(
                    st.session_state.rag,
                    user_query,
                    chat_history,
                    write_chunk
                )

                # Determine if it's a car listing response
                is_listing = bool(
                    "http" in partial_response and
                    not any(phrase in partial_response.lower() for phrase in [
                        "i couldn't find",
                        "i don't know",
                        "sorry",
                        "hello",
                        "hi there"
                    ])
                )

                
                # Save final streamed response to session state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": partial_response,
                    "is_listing": is_listing
                })


if __name__ == "__main__":
    main()