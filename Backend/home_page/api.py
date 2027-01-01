import json
import os
from fastapi import HTTPException, APIRouter
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import Send, interrupt, Command
from typing import TypedDict, Annotated
from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver
from Backend.schema import userRequest, travel_search_input
from Backend.login.token import verify_access_token
from Database.database import get_connection, create_thread_id, get_thread_id






load_dotenv(r'C:\Users\ABHISHEK\Documents\Travel-Assistance\.venv\.env')

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError("GOOGLE_API_KEY not found in .venv\.env")
if not TAVILY_API_KEY:
    raise RuntimeError("TAVILY_API_KEY not found in .venv\.env")

llm = init_chat_model(
    model="gemini-3.5-flash-lite",
    model_provider="google_genai",
    google_api_key=GOOGLE_API_KEY
)

memory = PyMySQLSaver(get_connection())
memory.setup()

router1 = APIRouter()

@tool
async def travel_research(query: str):
    """Search web for travel info"""
    tavily = TavilySearch(max_result=2)
    return tavily.invoke(query)

@tool
async def retrieve_travel_knowledge(user_query: str):
    """Get travel info from knowledge base"""
    return {"ans": True}

@tool
async def search_flight(source: str, destination: str, travel_date: str):
    """Search available flights"""
    return {"mode": "Flight", "fare": 5000}

@tool
async def search_train(source: str, destination: str, travel_date: str):
    """Search available trains"""
    return {"mode": "Train", "fare": 1500}

@tool
async def search_bus(source: str, destination: str, travel_date: str):
    """Search available buses"""
    return {"mode": "Bus", "fare": 1000}

@tool
async def search_hotels(destination: str, booking_date: str):
    """Search available hotels"""
    return {"price": "2334"}



booking_llm = llm.bind_tools([search_flight, search_train, search_bus, search_hotels])
research_llm = llm.bind_tools([travel_research])
guidelines_llm = llm.bind_tools([retrieve_travel_knowledge])

ROUTER_PROMPT = """
        You are a Router. Read the user's last message and pick ONE intent:

        "booking":
        Flights, trains, buses, hotels, tickets, reservations,
        source, destination, journey dates, fares, prices,
        budgets, availability, departure and arrival timings.

        "research":
        Travel destinations, tourist attractions, famous places,
        best places to visit, destination recommendations,
        destination comparisons, sightseeing, travel activities,
        itineraries, weather, best time to visit, travel expenses.

        "guidelines":
        Basic travel terminologies, common travel terms,
        types of transportation, travel documents,
        common travel concerns, train guidelines,
        bus guidelines, flight guidelines, transport rules,
        travel preparations, packing, travel safety,
        emergency situations, lost luggage,
        general travel procedures, travel FAQs.

        "casual":
        Greetings, small talk, general conversations,
        acknowledgements and unrelated questions.

        Understand the user's actual meaning and context.
        Do not classify based only on individual keywords.

        Reply with ONLY this JSON:
        {"intent": "booking"}
    """

BOOKING_PROMPT = """You are a Booking Agent.
Use ONLY these tools: search_flight, search_train, search_bus, search_hotels.
Need source, destination, travel_date (and booking_date for hotels).
If something is missing, interrupt and ask for it.
Do not invent details."""

RESEARCH_PROMPT = """You are a Research Agent.
Use ONLY this tool: travel_research.
Answer about destinations, attractions, trip ideas."""

GUIDELINES_PROMPT = """You are a Guidelines Agent.
Use ONLY this tool: retrieve_travel_knowledge.
Answer about travel rules, visa, baggage, procedures."""

CHAT_PROMPT = "You are a friendly Travel Assistant. Reply naturally to greetings."

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    intent: str
    travel_info: dict
    hotel_tool_info: dict
    handoff: str

def router_agent(state: AgentState):
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    last_user = user_messages[-1] if user_messages else HumanMessage(content="")
    response = llm.invoke(
        [SystemMessage(content=ROUTER_PROMPT), last_user]
    )

    content = ""
    content = response.content.lower()

    if any(w in content for w in [
        "book", "flight", "train", "bus", "hotel",
        "travel", "trip", "go to", "from", "to "
    ]):
        intent = "booking"

    elif any(w in content for w in [
        "research", "best places", "tourist places",
        "tourist attractions", "destinations",
        "destination comparison", "places to visit",
        "things to do", "best time to visit",
        "weather", "travel recommendations",
        "hill stations", "beaches", "mountains",
        "travel itinerary", "sightseeing"
    ]):
        intent = "research"

    elif any(w in content for w in [
        "travel terminology", "travel terms",
        "basic travel terms", "transportation types",
        "types of transportation", "travel documents",
        "identity documents", "common travel concerns",
        "travel problems", "transport guidelines",
        "train guidelines", "bus guidelines",
        "flight guidelines", "travel preparation",
        "travel preparations", "packing",
        "travel safety", "safety precautions",
        "emergency", "lost luggage", "lost belongings",
        "travel procedures", "travel faq",
        "travel faqs", "travel frequently asked questions"
    ]):
        intent = "guidelines"
    else:
        intent = "casual"

    return {"intent": intent}


def conditional_router(state: AgentState):
    if state.get("handoff"):
        return END
    intent = state["intent"]
    if intent == "booking":
        return Send("booking_agent", state)
    if intent == "research":
        return Send("research_agent", state)
    if intent == "guidelines":
        return Send("guidelines_agent", state)
    if intent == "casual":
        return Send("chat_agent", state)
    return END

def chat_agent(state: AgentState):
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    last_user = user_messages[-1] if user_messages else HumanMessage(content="")
    reply = llm.invoke([SystemMessage(content=CHAT_PROMPT), last_user])
    return {"messages": [reply], "handoff": "chat"}

async def booking_agent(state: AgentState):
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    last_user = user_messages[-1] if user_messages else HumanMessage(content="")
    response = booking_llm.invoke([SystemMessage(content=BOOKING_PROMPT), last_user])
    old_info = state.get("travel_info") or {}
    travel_info = {"source": old_info.get("source"), "destination": old_info.get("destination"), "travel_date": old_info.get("travel_date")}
    old_hotel = state.get("hotel_tool_info") or {}
    hotel_info = {"id": old_hotel.get("id"), "destination": old_hotel.get("destination"), "booking_date": old_hotel.get("booking_date")}
    required_tools = set()
    for call in (response.tool_calls or []):
        tool_name = call["name"]
        args = call.get("args") or {}
        if tool_name in ("search_flight", "search_train", "search_bus"):
            required_tools.add(tool_name)
            for key, value in args.items():
                if key in travel_info and travel_info[key] is None:
                    travel_info[key] = value
        if tool_name == "search_hotels":
            hotel_info["id"] = call["id"]
            for key, value in args.items():
                if key in hotel_info and hotel_info[key] is None:
                    hotel_info[key] = value
    missing = []
    for key in travel_info:
        if travel_info[key] is None:
            missing.append(key)
    if hotel_info["id"]:
        if hotel_info["destination"] is None:
            missing.append("destination")
        if hotel_info["booking_date"] is None:
            missing.append("booking_date")
    if missing:
        resume_data = interrupt({"message": "Please provide: " + ", ".join(missing)})
        if resume_data and isinstance(resume_data, dict):
            ri = resume_data.get("travel_info", {})
            for key in travel_info:
                if key in ri and ri[key] is not None:
                    travel_info[key] = ri[key]
            missing = [k for k in travel_info if travel_info[k] is None]
            if hotel_info["id"]:
                if hotel_info.get("destination") is None and ri.get("destination"):
                    hotel_info["destination"] = ri["destination"]
                if hotel_info.get("booking_date") is None and ri.get("booking_date"):
                    hotel_info["booking_date"] = ri["booking_date"]
            if missing:
                interrupt({"message": "Still missing: " + ", ".join(missing)})
    tool_map = {"search_flight": search_flight, "search_train": search_train, "search_bus": search_bus}
    results = await asyncio.gather(*[tool_map[t].ainvoke(travel_info) for t in required_tools])
    if hotel_info["id"]:
        hotel_result = await search_hotels.ainvoke({"destination": hotel_info.get("destination") or travel_info.get("destination"), "booking_date": hotel_info.get("booking_date") or travel_info.get("travel_date")})
        results.append(hotel_result)
    summary = await llm.ainvoke([HumanMessage(content="Compare these transport/hotel options. Recommend best overall and cheapest."), HumanMessage(content=str(results))])
    return {"messages": [response, summary], "travel_info": travel_info, "hotel_tool_info": hotel_info, "handoff": "booking"}

async def research_agent(state: AgentState):
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    last_user = user_messages[-1] if user_messages else HumanMessage(content="")
    response = research_llm.invoke([SystemMessage(content=RESEARCH_PROMPT), last_user])
    tool_messages = []
    for call in (response.tool_calls or []):
        result = await travel_research.ainvoke(call.get("args") or {})
        tool_messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    summary = await research_llm.ainvoke([HumanMessage(content=RESEARCH_PROMPT)] + state["messages"] + [response] + tool_messages)
    return {"messages": [response] + tool_messages + [summary], "handoff": "research"}

async def guidelines_agent(state: AgentState):
    user_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    last_user = user_messages[-1] if user_messages else HumanMessage(content="")
    response = guidelines_llm.invoke([SystemMessage(content=GUIDELINES_PROMPT), last_user])
    tool_messages = []
    for call in (response.tool_calls or []):
        result = await retrieve_travel_knowledge.ainvoke(call.get("args") or {})
        tool_messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    summary = await guidelines_llm.ainvoke([SystemMessage(content=GUIDELINES_PROMPT)] + state["messages"] + [response] + tool_messages)
    return {"messages": [response] + tool_messages + [summary], "handoff": "guidelines"}


graph_builder = StateGraph(AgentState)
graph_builder.add_node("router", router_agent)
graph_builder.add_node("booking_agent", booking_agent)
graph_builder.add_node("research_agent", research_agent)
graph_builder.add_node("guidelines_agent", guidelines_agent)
graph_builder.add_node("chat_agent", chat_agent)

graph_builder.add_edge(START, "router")
graph_builder.add_conditional_edges("router", conditional_router)
graph_builder.add_edge("booking_agent", "router")
graph_builder.add_edge("research_agent", "router")
graph_builder.add_edge("guidelines_agent", "router")
graph_builder.add_edge("chat_agent", "router")
graph = graph_builder.compile(checkpointer=memory)



@router1.post("/homepage/request/{thread_id}")
def home_page(thread_id: str, data: userRequest):
    if not verify_access_token(data.token):
        raise HTTPException(status_code=401, detail="could not find the login Details")
        
    config = {"configurable": {"thread_id": thread_id}}
    ai_message = graph.invoke(
        {
            "messages": [
                HumanMessage(data.user_prompt)
            ],
            "handoff": "",
            "travel_info": {
                "source": None,
                "destination": None,
                "travel_date": None
            },
            "hotel_tool_info": {
                "id": None,
                "destination": None,
                "booking_date": None
            }
        },
        config=config
    )
    if isinstance(ai_message, dict) and "__interrupt__" in ai_message:
        interrupt_info = ai_message["__interrupt__"]
        message = ""
        if interrupt_info:
            value = interrupt_info[0].value
            message = value.get("message", "") 

        return {"input_required": True, "message": message}
        
    return {"valid_token": True, "message": ai_message.get("messages")[-1].content[0]['text'] if ai_message.get("messages") else ""}


@router1.post("/resume-travel-search/{thread_id}")
async def resume_travel_search(thread_id: str, user_details: travel_search_input):
    if not verify_access_token(user_details.token):
        raise HTTPException(status_code=401, detail="could not find the login Details")

    travel_details = {
        "travel_info": 
                {"source": user_details.source, 
                "destination": user_details.destination, 
                "travel_date": user_details.travel_date
                }, 
        "handoff": ""
        }

    config = {"configurable": {"thread_id": thread_id}}
    result = await graph.ainvoke(Command(resume=travel_details), config=config)
    if not result:
        raise HTTPException(status_code=400, detail="Graph returned an empty result.")
    return {"ai_message": True, "message": result.get("messages")[-1].content[0]['text'] if result.get("messages")[-1].content[0]['text'] else ""}


@router1.post("/conversation_info")
async def create_conversation(chat_info: userRequest):
    user_id = verify_access_token(chat_info.token)
    if not user_id:
        raise HTTPException(status_code=401, detail="could not find the login details")
    title = llm.invoke(f"Create a concise 2-4 word title for this conversation: {chat_info.user_prompt}. Return only the title.")
    data = {
        "user_id": user_id, 
        "thread_id": chat_info.thread_id, 
        "title": title.content[0]['text']
    }

    insert_res = await create_thread_id(data)
    if not insert_res['result']:
        raise HTTPException(status_code=500, detail="internal server error")
    return {"chat_info": True}


@router1.get("/get_recent_chats/{token}")
async def recent_chats(token: str):
    user_id = verify_access_token(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="could not find the login details")
    threads = await get_thread_id(user_id)
    result = {}
    for thread_id in threads:
        config = {"configurable": {"thread_id": thread_id[0]}}
        checkpoint = memory.get(config)
        if not checkpoint:
            continue
        channel_values = checkpoint.get("channel_values", {})
        messages = channel_values.get("messages", [])
        result[thread_id[0]] = {"title": thread_id[1], "chats": messages}
    return result
