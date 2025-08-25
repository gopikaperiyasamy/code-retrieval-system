If you have Docker installed, just run:

docker run -p 6333:6333 -p 6334:6334 -v C:\Users\gopik\Downloads\github\qdrant_storage:/qdrant/storage qdrant/qdrant

Once Qdrant is running, then you can run:

python code_retrieval_system.py
