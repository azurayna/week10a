### Task: Project Setup
**Prompt:** "Set up the Week 10 assignment project with the required file structure, a `.venv` virtual environment, `requirements.txt`, `.streamlit/config.toml`, `.streamlit/secrets.toml`, `memory.json`, `ai_interaction_log.md`, and a `chats/` folder."
**AI Suggestion:** The AI suggested creating the required directory layout first, initializing a local git repository, creating a Windows virtual environment with `py -3.14 -m venv .venv`, adding `streamlit` and `requests` to `requirements.txt`, and using a placeholder `HF_TOKEN` entry in `secrets.toml` so the token would never be hardcoded in `app.py`.
**My Modifications & Reflections:** I kept the project structure exactly aligned with the assignment instructions and added a `.gitignore` entry for `.streamlit/secrets.toml` because the assignment warns not to push secrets to a public repository. The environment setup worked after switching from `python` to `py` on this machine.

### Task: Core Chat Application
**Prompt:** "Build the main Streamlit chat app so it uses `st.set_page_config`, reads the Hugging Face token from `st.secrets`, shows a clear error if the token is missing, uses native Streamlit chat components, stores conversation history in `st.session_state`, and sends the full message history to the Hugging Face Inference Router."
**AI Suggestion:** The AI suggested organizing the app into helper functions for loading secrets, formatting messages, building API requests, handling API errors, and rendering the chat UI. It also suggested using `st.chat_message(...)` and `st.chat_input(...)` instead of custom CSS so the interface stayed within the assignment rules.
**My Modifications & Reflections:** I followed that structure and implemented the app with a clean separation between data loading, API calls, and UI rendering. I also made sure the app does not crash when the token is missing or invalid and instead shows a user-visible error. This matches the assignment requirement more closely than a simpler script would.

### Task: Chat Management And Persistence
**Prompt:** "Extend the app so it supports multiple chats in the sidebar, includes a New Chat button, lets the user switch between chats, delete chats, and save each chat as its own JSON file in the `chats/` directory."
**AI Suggestion:** The AI suggested giving every chat a unique `chat_id`, storing a `title`, `created_at`, `updated_at`, and full `messages` list for each chat, loading all existing JSON files at startup, and deleting the file from disk when the user deletes a chat in the UI.
**My Modifications & Reflections:** I used that file-per-chat approach because it maps directly to the assignment instructions and makes persistence easy to verify. I also added automatic chat titles based on the first user message and made sure the active chat switches cleanly if the current chat is deleted.

### Task: Response Streaming
**Prompt:** "Add streaming so the model response appears incrementally in the Streamlit chat interface instead of waiting for the full response. Use `stream=True` with the Hugging Face Inference Router and handle SSE chunks correctly."
**AI Suggestion:** The AI suggested parsing `data:` lines from the streamed response, extracting `choices[0].delta.content`, appending chunks into a full assistant message, and updating a placeholder as each chunk arrives. It also suggested adding a very short delay so streaming remains visible even if the small model responds too quickly.
**My Modifications & Reflections:** I kept the streaming logic and added a small delay between chunks because the assignment explicitly mentions that the visible streaming effect may otherwise be too fast with this model. I also made sure the final combined response is saved into the chat history after streaming completes.

### Task: User Memory
**Prompt:** "After each assistant response, make a second API call to extract user preferences or personal details from the user's latest message, store them in `memory.json`, show them in the sidebar, allow memory reset, and inject the stored memory into future prompts."
**AI Suggestion:** The AI suggested using a second prompt that asks the model to return only JSON for stable user traits such as name, language, interests, communication style, favorite topics, goals, or location. It also suggested merging new memory into existing saved memory rather than overwriting the whole file each time.
**My Modifications & Reflections:** I adopted the JSON extraction approach and added merging logic so repeated conversations can build memory gradually over time. I also added a sidebar expander to display the current memory and a clear button to reset it, which makes the feature easier to demonstrate during grading.

### Task: Verification And Submission Prep
**Prompt:** "Verify that the app runs from the virtual environment, that dependencies are installed correctly, that the file structure matches the submission requirements, and that the secrets handling is safe for local testing and future deployment."
**AI Suggestion:** The AI suggested installing dependencies in `.venv`, compiling `app.py` with `py_compile`, checking the file structure, and leaving `HF_TOKEN` blank in `.streamlit/secrets.toml` until the real token is entered locally. It also suggested keeping the secrets file out of git while still including it in the final assignment submission.
**My Modifications & Reflections:** I verified the Python file compiled successfully and confirmed that the project contains the required files. I still need to paste in the actual Hugging Face token before fully testing live API responses and before deployment, but the code is set up so the token is loaded from the correct place and never hardcoded into `app.py`.
