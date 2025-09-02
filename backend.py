from langgraph.graph import StateGraph, START,END
from typing import TypedDict ,Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph.message import add_messages
import os
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model = ChatGoogleGenerativeAI(model="gemini-2.0-flash",
                               api_key=api_key)


# define state

class ChatState(TypedDict): 
    messages : Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState) -> ChatState:
    messages  =  state['messages']
    response = model.invoke(messages)
    return {"messages": [response]}



checkpoint = MemorySaver()


graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)



chatbot  =  graph.compile(checkpointer=checkpoint)
# thred_id = "1"
# config =  {"configurable": {"thread_id": thred_id}}

# for message_chunk, metadata in chatbot.stream({"messages":[HumanMessage(content = "blog on ai" )]}, config=config, stream_mode = 'messages'):
#     if message_chunk.content:
#         print(message_chunk.content, end = ' ' , flush=True)


 


