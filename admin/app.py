import boto3
import streamlit as st
import os
import uuid

## s3 client

s3_client = boto3.client("s3", region_name="us-east-1")
BUCKET_NAME = os.getenv("BUCKET_NAME")


## bedrock

from langchain_community.embeddings import BedrockEmbeddings

## text splitter

from langchain.text_splitter import RecursiveCharacterTextSplitter

## doc loader

from langchain_community.document_loaders import PyPDFLoader


## FAISS

from langchain_community.vectorstores import FAISS


bedrock_client = boto3.client(service_name="bedrock-runtime");
bedrock_embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v1",client=bedrock_client)






def split_text(pages, chunk_size, chunk_overlap):
    text_slitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = text_slitter.split_documents(pages)
    return docs

def create_vector_store(request_id, splitted_docs):
    vector_store_faiss = FAISS.from_documents(splitted_docs,bedrock_embeddings)
    file_name = f"{request_id}.bin"
    folder_path = "/temp/"
    vector_store_faiss.save_local(index_name=file_name, folder_path=folder_path)

    ## upload to s3

    s3_client.upload_file(Filename=folder_path + "/" + file_name + ".faiss", Bucket=BUCKET_NAME, Key="my_faiss.faiss")
    s3_client.upload_file(Filename=folder_path + "/" + file_name + ".pkl", Bucket=BUCKET_NAME, Key="my_faiss.pkl")                  
                          
    return True










def main():
   st.title("Admin Dashboard")
   st.write("Welcome to the Admin Dashboard")

   uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

   if uploaded_file is not None:
      
      request_id = str(uuid.uuid4())

      st.write(f"Processing file with request ID: {request_id}")

      saved_file_name = f"{request_id}.pdf"

      with open(saved_file_name, mode= "wb") as w:
         w.write(uploaded_file.getvalue())


      loader= PyPDFLoader(saved_file_name)

      pages = loader.load_and_split()

      st.write(f"Number of pages in the PDF: {len(pages)}")
      
      splitted_docs = split_text(pages, chunk_size=1000, chunk_overlap=200)

      st.write(f"Number of splitted documents: {len(splitted_docs)}")   

      st.write("=========================")

      st.write(splitted_docs[0].page_content)

      st.write("=========================")

      st.write(splitted_docs[1].page_content)
      

      ## vector store

      st.write("Creating vector store...")
      result = create_vector_store(request_id, splitted_docs)

      if result:
         st.write("Vector store created successfully!-pdf processing successful")
      else:
         st.write("Failed to create vector store.")

      





if __name__ == "__main__":
   main();
