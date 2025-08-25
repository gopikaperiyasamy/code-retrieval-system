import streamlit as st
import os
import tempfile
import shutil
import ast
import hashlib
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple
import asyncio
from datetime import datetime

# Core dependencies
import git
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Qdrant
from langchain.chains import RetrievalQA
from langchain.schema import Document

# Fixed Google Generative AI import
from langchain_google_genai import ChatGoogleGenerativeAI

# Alternative embedding options
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.embeddings import OpenAIEmbeddings
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.embeddings import HuggingFaceInstructEmbeddings

# Google embeddings (optional)
try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    GOOGLE_EMBEDDINGS_AVAILABLE = True
except ImportError:
    GOOGLE_EMBEDDINGS_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Advanced Coding Assistant",
    page_icon="🧠",
    layout="wide"
)

# Initialize session state
if 'qdrant_client' not in st.session_state:
    st.session_state.qdrant_client = None
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'qa_chain' not in st.session_state:
    st.session_state.qa_chain = None
if 'ingested_repos' not in st.session_state:
    st.session_state.ingested_repos = []


class MerkleNode:
    """Merkle tree node for code hashing"""

    def __init__(self, data: str = None, left=None, right=None):
        self.data = data
        self.left = left
        self.right = right
        self.hash = self.calculate_hash()

    def calculate_hash(self) -> str:
        if self.data:
            return hashlib.sha256(self.data.encode()).hexdigest()
        else:
            left_hash = self.left.hash if self.left else ""
            right_hash = self.right.hash if self.right else ""
            combined = left_hash + right_hash
            return hashlib.sha256(combined.encode()).hexdigest()


class CodeDependencyAnalyzer:
    """Advanced AST-based dependency analyzer"""

    def __init__(self):
        self.dependency_graph = {}
        self.function_definitions = {}
        self.class_definitions = {}
        self.imports = {}

    def analyze_file(self, file_path: str, content: str) -> Dict[str, Any]:
        """Analyze Python file for dependencies and structure"""
        try:
            tree = ast.parse(content)
            analysis = {
                'file_path': file_path,
                'imports': [],
                'functions': [],
                'classes': [],
                'dependencies': [],
                'complexity_score': 0,
                'merkle_hash': self.create_merkle_hash(content)
            }

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        analysis['imports'].append({
                            'module': alias.name,
                            'alias': alias.asname,
                            'line': node.lineno
                        })

                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    for alias in node.names:
                        analysis['imports'].append({
                            'from': module,
                            'import': alias.name,
                            'alias': alias.asname,
                            'line': node.lineno
                        })

                elif isinstance(node, ast.FunctionDef):
                    func_info = {
                        'name': node.name,
                        'line_start': node.lineno,
                        'line_end': node.end_lineno if hasattr(node, 'end_lineno') else node.lineno,
                        'args': [arg.arg for arg in node.args.args],
                        'decorators': [d.id if isinstance(d, ast.Name) else str(d) for d in node.decorator_list],
                        'docstring': ast.get_docstring(node)
                    }
                    analysis['functions'].append(func_info)

                elif isinstance(node, ast.ClassDef):
                    class_info = {
                        'name': node.name,
                        'line_start': node.lineno,
                        'line_end': node.end_lineno if hasattr(node, 'end_lineno') else node.lineno,
                        'bases': [base.id if isinstance(base, ast.Name) else str(base) for base in node.bases],
                        'decorators': [d.id if isinstance(d, ast.Name) else str(d) for d in node.decorator_list],
                        'methods': [],
                        'docstring': ast.get_docstring(node)
                    }

                    for item in node.body:
                        if isinstance(item, ast.FunctionDef):
                            class_info['methods'].append({
                                'name': item.name,
                                'line_start': item.lineno,
                                'line_end': item.end_lineno if hasattr(item, 'end_lineno') else item.lineno,
                                'args': [arg.arg for arg in item.args.args]
                            })

                    analysis['classes'].append(class_info)

            # Calculate complexity score
            analysis['complexity_score'] = len(analysis['functions']) + len(analysis['classes']) * 2

            return analysis

        except Exception as e:
            st.error(f"Error analyzing {file_path}: {str(e)}")
            return None

    def create_merkle_hash(self, content: str) -> str:
        """Create Merkle tree hash for code content"""
        lines = content.split('\n')
        if not lines:
            return hashlib.sha256(b'').hexdigest()

        # Create leaf nodes
        nodes = [MerkleNode(line) for line in lines]

        # Build tree bottom-up
        while len(nodes) > 1:
            new_level = []
            for i in range(0, len(nodes), 2):
                left = nodes[i]
                right = nodes[i + 1] if i + 1 < len(nodes) else None
                new_level.append(MerkleNode(left=left, right=right))
            nodes = new_level

        return nodes[0].hash if nodes else hashlib.sha256(b'').hexdigest()


class EmbeddingModelFactory:
    """Factory class for creating different embedding models"""

    @staticmethod
    def create_embedding_model(model_type: str, **kwargs):
        """Create embedding model based on type"""

        if model_type == "huggingface_default":
            # Default sentence-transformers model (good for code)
            return HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )

        elif model_type == "huggingface_code":
            # Specialized for code understanding
            return HuggingFaceEmbeddings(
                model_name="microsoft/codebert-base",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )

        elif model_type == "huggingface_instruct":
            # Instruction-following embeddings
            return HuggingFaceInstructEmbeddings(
                model_name="hkunlp/instructor-base",
                model_kwargs={'device': 'cpu'},
                embed_instruction="Represent this code for semantic search:",
                query_instruction="Represent this query for searching relevant code:"
            )

        elif model_type == "sentence_transformers":
            # Direct sentence-transformers usage
            return SentenceTransformerEmbeddings(
                model_name="all-mpnet-base-v2"
            )

        elif model_type == "openai":
            # OpenAI embeddings (requires API key)
            openai_api_key = kwargs.get('openai_api_key')
            if not openai_api_key:
                raise ValueError("OpenAI API key required for OpenAI embeddings")
            return OpenAIEmbeddings(
                openai_api_key=openai_api_key,
                model="text-embedding-ada-002"
            )

        elif model_type == "google" and GOOGLE_EMBEDDINGS_AVAILABLE:
            # Google embeddings (requires API key)
            google_api_key = kwargs.get('google_api_key')
            if not google_api_key:
                raise ValueError("Google API key required for Google embeddings")
            return GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=google_api_key
            )

        else:
            if model_type == "google" and not GOOGLE_EMBEDDINGS_AVAILABLE:
                raise ValueError("Google embeddings not available. Install langchain-google-genai")
            raise ValueError(f"Unknown embedding model type: {model_type}")


class CodeIngestionSystem:
    """Advanced code ingestion with semantic understanding"""

    def __init__(self, qdrant_url: str = "localhost", qdrant_port: int = 6333):
        self.qdrant_client = QdrantClient(host=qdrant_url, port=qdrant_port)
        self.analyzer = CodeDependencyAnalyzer()
        self.embeddings = None
        self.collection_name = "code_repository"
        self.embedding_dimension = 384  # Default for all-MiniLM-L6-v2

    def initialize_embeddings(self, embedding_type: str, **kwargs):
        """Initialize embedding model"""
        self.embeddings = EmbeddingModelFactory.create_embedding_model(embedding_type, **kwargs)

        # Set embedding dimension based on model type
        dimension_map = {
            "huggingface_default": 384,  # all-MiniLM-L6-v2
            "huggingface_code": 768,  # microsoft/codebert-base
            "huggingface_instruct": 768,  # hkunlp/instructor-base
            "sentence_transformers": 768,  # all-mpnet-base-v2
            "openai": 1536,  # text-embedding-ada-002
            "google": 768  # models/embedding-001
        }

        self.embedding_dimension = dimension_map.get(embedding_type, 384)

    def setup_collection(self):
        """Setup Qdrant collection with optimized configuration"""
        try:
            # Try to get collection info, create if doesn't exist
            try:
                self.qdrant_client.get_collection(self.collection_name)
                st.info("Using existing Qdrant collection")
            except:
                self.qdrant_client.create_collection(
                        collection_name=self.collection_name,
                        vectors_config=models.VectorParams(
                            size=self.embedding_dimension,
                            distance=models.Distance.COSINE
                        )
                    )
                st.success("Created new Qdrant collection")

        except Exception as e:
            st.error(f"Error setting up Qdrant collection: {str(e)}")
            return False
        return True

    def clone_repository(self, github_url: str) -> str:
        """Clone GitHub repository to temporary directory"""
        temp_dir = tempfile.mkdtemp()
        try:
            repo = git.Repo.clone_from(github_url, temp_dir)
            st.success(f"Successfully cloned repository to {temp_dir}")
            return temp_dir
        except Exception as e:
            st.error(f"Error cloning repository: {str(e)}")
            shutil.rmtree(temp_dir, ignore_errors=True)
            return None

    def extract_python_files(self, repo_path: str) -> List[Tuple[str, str]]:
        """Extract all Python files from repository"""
        python_files = []
        repo_path = Path(repo_path)

        for py_file in repo_path.rglob("*.py"):
            try:
                with open(py_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                relative_path = py_file.relative_to(repo_path)
                python_files.append((str(relative_path), content))
            except Exception as e:
                st.warning(f"Could not read {py_file}: {str(e)}")

        return python_files

    def create_semantic_chunks(self, file_path: str, content: str, analysis: Dict) -> List[Document]:
        """Create semantically meaningful chunks from code"""
        documents = []
        lines = content.split('\n')

        # Create document for entire file
        file_metadata = {
            'file_path': file_path,
            'type': 'file_overview',
            'merkle_hash': analysis['merkle_hash'],
            'complexity_score': analysis['complexity_score'],
            'total_functions': len(analysis['functions']),
            'total_classes': len(analysis['classes']),
            'imports': json.dumps(analysis['imports'])
        }

        documents.append(Document(
            page_content=f"File: {file_path}\n\nOverview:\n{content[:1000]}...",
            metadata=file_metadata
        ))

        # Create documents for functions
        for func in analysis['functions']:
            start_line = func['line_start'] - 1
            end_line = func.get('line_end', start_line + 10)
            func_content = '\n'.join(lines[start_line:end_line])

            func_metadata = {
                'file_path': file_path,
                'type': 'function',
                'name': func['name'],
                'line_start': func['line_start'],
                'line_end': func.get('line_end', func['line_start']),
                'args': json.dumps(func['args']),
                'docstring': func.get('docstring', ''),
                'merkle_hash': analysis['merkle_hash']
            }

            documents.append(Document(
                page_content=f"Function: {func['name']}\nFile: {file_path}\n\n{func_content}",
                metadata=func_metadata
            ))

        # Create documents for classes
        for cls in analysis['classes']:
            start_line = cls['line_start'] - 1
            end_line = cls.get('line_end', start_line + 20)
            class_content = '\n'.join(lines[start_line:end_line])

            class_metadata = {
                'file_path': file_path,
                'type': 'class',
                'name': cls['name'],
                'line_start': cls['line_start'],
                'line_end': cls.get('line_end', cls['line_start']),
                'methods': json.dumps([m['name'] for m in cls['methods']]),
                'bases': json.dumps(cls['bases']),
                'docstring': cls.get('docstring', ''),
                'merkle_hash': analysis['merkle_hash']
            }

            documents.append(Document(
                page_content=f"Class: {cls['name']}\nFile: {file_path}\n\n{class_content}",
                metadata=class_metadata
            ))

        return documents

    def ingest_repository(self, github_url: str, progress_callback=None) -> bool:
        """Complete repository ingestion pipeline"""
        try:
            # Clone repository
            repo_path = self.clone_repository(github_url)
            if not repo_path:
                return False

            # Extract Python files
            python_files = self.extract_python_files(repo_path)
            if not python_files:
                st.warning("No Python files found in repository")
                return False

            st.info(f"Found {len(python_files)} Python files")

            # Process each file
            all_documents = []
            progress_bar = st.progress(0) if progress_callback else None

            for i, (file_path, content) in enumerate(python_files):
                # Analyze file
                analysis = self.analyzer.analyze_file(file_path, content)
                if analysis:
                    # Create semantic chunks
                    documents = self.create_semantic_chunks(file_path, content, analysis)
                    all_documents.extend(documents)

                if progress_bar:
                    progress_bar.progress((i + 1) / len(python_files))

            # Store in Qdrant
            if all_documents:
                vectorstore = Qdrant.from_documents(
                    documents=all_documents,
                    embedding=self.embeddings,
                    url=f"http://localhost:6333",
                    collection_name=self.collection_name,
                )

                st.success(f"Successfully ingested {len(all_documents)} code chunks")

                # Cleanup
                shutil.rmtree(repo_path, ignore_errors=True)
                return True
            else:
                st.error("No documents created from repository")
                return False

        except Exception as e:
            st.error(f"Error during ingestion: {str(e)}")
            return False


def initialize_system(embedding_type: str, google_api_key: str, openai_api_key: str = None):
    """Initialize the complete system"""
    if not google_api_key:
        return False

    try:
        # Initialize ingestion system
        ingestion_system = CodeIngestionSystem()

        # Initialize embeddings with selected model
        embedding_kwargs = {}
        if embedding_type == "openai" and openai_api_key:
            embedding_kwargs['openai_api_key'] = openai_api_key
        elif embedding_type == "google":
            embedding_kwargs['google_api_key'] = google_api_key

        ingestion_system.initialize_embeddings(embedding_type, **embedding_kwargs)

        if not ingestion_system.setup_collection():
            return False

        # Initialize QA chain with FIXED LLM
        vectorstore = Qdrant(
            client=ingestion_system.qdrant_client,
            collection_name=ingestion_system.collection_name,
            embeddings=ingestion_system.embeddings
        )

        # FIXED: Use ChatGoogleGenerativeAI with correct model name
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",  # Use newer model
            google_api_key=google_api_key,
            temperature=0.2,
            max_output_tokens=8192,  # Use max_output_tokens instead of max_tokens
            top_p=0.8,
            timeout=60,  # Add timeout to prevent endless processing
            max_retries=2,  # Add retry limit
            transport="rest"  # Use REST transport to avoid async issues
        )

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
            return_source_documents=True
        )

        # Store in session state
        st.session_state.qdrant_client = ingestion_system.qdrant_client
        st.session_state.vectorstore = vectorstore
        st.session_state.qa_chain = qa_chain
        st.session_state.ingestion_system = ingestion_system

        return True

    except Exception as e:
        st.error(f"System initialization failed: {str(e)}")
        return False


def ingestion_page():
    """Repository ingestion interface"""
    st.title("🔧 Code Repository Ingestion")
    st.markdown("---")

    # API Keys and Model Selection
    col1, col2 = st.columns(2)

    with col1:
        google_api_key = st.text_input(
            "Google API Key (for LLM)",
            type="password",
            help="Enter your Google Generative AI API key for the LLM"
        )

    with col2:
        openai_api_key = st.text_input(
            "OpenAI API Key (optional)",
            type="password",
            help="Only needed if using OpenAI embeddings"
        )

    # Embedding model selection
    st.markdown("### 🧠 Embedding Model Selection")

    available_models = [
        "huggingface_default",
        "huggingface_code",
        "huggingface_instruct",
        "sentence_transformers",
        "openai"
    ]

    # Add Google embeddings if available
    if GOOGLE_EMBEDDINGS_AVAILABLE:
        available_models.append("google")

    embedding_type = st.selectbox(
        "Choose Embedding Model",
        available_models,
        help="Select the embedding model for code understanding"
    )

    # Model descriptions
    model_descriptions = {
        "huggingface_default": "**all-MiniLM-L6-v2**: Fast, lightweight, good general performance (384D)",
        "huggingface_code": "**CodeBERT**: Specialized for code understanding (768D)",
        "huggingface_instruct": "**Instructor**: Instruction-following embeddings (768D)",
        "sentence_transformers": "**all-mpnet-base-v2**: High quality general embeddings (768D)",
        "openai": "**text-embedding-ada-002**: OpenAI's latest embedding model (1536D)",
        "google": "**Google Embedding-001**: Google's embedding model (768D)"
    }

    st.info(model_descriptions[embedding_type])

    if embedding_type == "openai" and not openai_api_key:
        st.warning("OpenAI API key is required for OpenAI embeddings")
        return

    if google_api_key:
        st.session_state.google_api_key = google_api_key
        st.session_state.openai_api_key = openai_api_key
        st.session_state.embedding_type = embedding_type

        if not st.session_state.get('system_initialized', False):
            with st.spinner("Initializing system..."):
                if initialize_system(embedding_type, google_api_key, openai_api_key):
                    st.session_state.system_initialized = True
                    st.success(f"✅ System initialized with {embedding_type} embeddings!")
                else:
                    st.error("❌ System initialization failed")
                    return
    else:
        st.warning("Please enter your Google API key to continue")
        return

    st.markdown("### Repository Ingestion")

    # GitHub URL input
    github_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/username/repository",
        help="Enter the full GitHub repository URL"
    )

    # Ingestion settings
    col1, col2 = st.columns(2)
    with col1:
        chunk_strategy = st.selectbox(
            "Chunking Strategy",
            ["Semantic (Functions/Classes)", "Fixed Size", "Hybrid"],
            help="Choose how to split code for ingestion"
        )

    with col2:
        include_tests = st.checkbox(
            "Include Test Files",
            value=True,
            help="Whether to include test files in ingestion"
        )

    # Ingestion button
    if st.button("🚀 Ingest Repository", type="primary"):
        if not github_url:
            st.error("Please enter a GitHub repository URL")
            return

        if not github_url.startswith("https://github.com/"):
            st.error("Please enter a valid GitHub repository URL")
            return

        with st.spinner("Ingesting repository... This may take a few minutes."):
            success = st.session_state.ingestion_system.ingest_repository(
                github_url,
                progress_callback=True
            )

            if success:
                st.session_state.ingested_repos.append({
                    'url': github_url,
                    'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'strategy': chunk_strategy,
                    'embedding_model': embedding_type
                })
                st.success("🎉 Repository ingested successfully!")
            else:
                st.error("❌ Repository ingestion failed")

    # Show ingested repositories
    if st.session_state.ingested_repos:
        st.markdown("### 📚 Ingested Repositories")
        for i, repo in enumerate(st.session_state.ingested_repos):
            with st.expander(f"Repository {i + 1}: {repo['url'].split('/')[-1]}"):
                st.write(f"**URL:** {repo['url']}")
                st.write(f"**Ingested:** {repo['timestamp']}")
                st.write(f"**Strategy:** {repo['strategy']}")
                st.write(f"**Embedding Model:** {repo.get('embedding_model', 'Unknown')}")


def assistant_page():
    """AI Assistant interface with code retrieval"""
    st.title("🤖 AI Coding Assistant")
    st.markdown("---")

    if not st.session_state.get('system_initialized', False):
        st.warning("⚠️ Please initialize the system in the Ingestion page first")
        return

    if not st.session_state.ingested_repos:
        st.info("💡 No repositories ingested yet. Please ingest a repository first.")
        return

    # Chat interface
    st.markdown("### 💬 Ask about your code")

    # Initialize chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for chat in st.session_state.chat_history:
        with st.chat_message(chat["role"]):
            st.write(chat["content"])
            if chat["role"] == "assistant" and "sources" in chat:
                with st.expander("📄 Retrieved Code Sources"):
                    for source in chat["sources"]:
                        st.code(source, language="python")

    # Chat input
    user_question = st.chat_input("Ask about your code...")

    if user_question:
        # Add user message to chat
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.write(user_question)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Query the system
                    result = st.session_state.qa_chain({
                        "query": user_question
                    })

                    response = result["result"]
                    source_docs = result.get("source_documents", [])

                    st.write(response)

                    # Show retrieved code
                    if source_docs:
                        with st.expander("📄 Retrieved Code Sources"):
                            for i, doc in enumerate(source_docs):
                                metadata = doc.metadata
                                st.markdown(f"**Source {i + 1}:** `{metadata.get('file_path', 'Unknown')}`")

                                if metadata.get('type') == 'function':
                                    st.markdown(
                                        f"Function: `{metadata.get('name')}` (Lines {metadata.get('line_start')}-{metadata.get('line_end')})")
                                elif metadata.get('type') == 'class':
                                    st.markdown(
                                        f"Class: `{metadata.get('name')}` (Lines {metadata.get('line_start')}-{metadata.get('line_end')})")

                                st.code(doc.page_content, language="python")
                                st.markdown("---")

                    # Add assistant response to chat
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response,
                        "sources": [doc.page_content for doc in source_docs]
                    })

                except Exception as e:
                    error_msg = f"Error generating response: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg
                    })

    # Sidebar with system info
    with st.sidebar:
        st.markdown("### 📊 System Status")

        if st.session_state.get('system_initialized'):
            st.success("✅ System Active")
            if 'embedding_type' in st.session_state:
                st.info(f"**Embedding Model:** {st.session_state.embedding_type}")
        else:
            st.error("❌ System Inactive")

        st.markdown(f"**Ingested Repos:** {len(st.session_state.ingested_repos)}")

        if st.button("🔄 Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

        st.markdown("### 🔧 Advanced Features")
        st.markdown("""
        - **Semantic Code Search**: Find functions and classes by meaning
        - **Dependency Analysis**: Understand code relationships
        - **Merkle Tree Hashing**: Code integrity verification
        - **AST Analysis**: Deep code structure understanding
        - **Multiple Embedding Models**: Choose the best model for your use case
        """)

        st.markdown("### 🧠 Available Embedding Models")
        st.markdown("""
        - **HuggingFace Default**: Fast and efficient
        - **CodeBERT**: Specialized for code
        - **Instructor**: Instruction-following
        - **Sentence Transformers**: High quality
        - **OpenAI**: State-of-the-art performance
        - **Google**: Google's embedding model
        """)


def main():
    """Main application"""
    st.sidebar.title("🧠 Advanced Coding Assistant")

    # Navigation
    page = st.sidebar.radio(
        "Navigate",
        ["🔧 Code Ingestion", "🤖 AI Assistant"],
        index=0
    )

    # Route to appropriate page
    if page == "🔧 Code Ingestion":
        ingestion_page()
    else:
        assistant_page()

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 💡 Features")
    st.sidebar.markdown("""
    - GitHub repository cloning
    - Advanced AST analysis
    - Merkle tree code hashing
    - Semantic code chunking
    - Qdrant vector storage
    - Google Gemini LLM (Fixed!)
    - Multiple embedding models
    - Interactive code chat
    """)

    # Installation instructions
    st.sidebar.markdown("### 📦 Installation")



if __name__ == "__main__":
    main()
