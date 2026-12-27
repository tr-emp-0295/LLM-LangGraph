import express from "express"
import dotenv from "dotenv"
import {GoogleGenAI} from '@google/genai';
import { ChatGoogleGenerativeAI } from "@langchain/google-genai"
import { ChatGroq } from "@langchain/groq";
import { Annotation, MemorySaver, MessagesAnnotation, StateGraph } from "@langchain/langgraph";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";

dotenv.config();

const app = express();
app.use(express.json());

const PORT=5000;

// without using langchain
// const ai = new GoogleGenAI({
//   apiKey:process.env.GEMINI_API_KEY
// });

// app.post("/ai", async (req, res) => {
//     try {
//       const {input} = req.body;
//         const response = await ai.models.generateContent({
//             model: 'gemini-3.5-flash',
//             contents: [
//               {role:"user",
//                 parts: [{text: input}]
//               }
//             ],
//             config: {
//               systemInstruction: "You are an assistant and your name is Jarvis."
//             }
//         });
//         res.status(200).json({"ai": response.text});

//     } catch (error) {
//         console.log("Gemini Error:", error.message);
//         res.status(500).send(error.message);
//     }
// });


// with LangChain
// const llm = new ChatGoogleGenerativeAI({
//     model: "gemini-4-hydrogen",
// })


// Tavily is used to search externally for real time data like date/temperature
const tool = new TavilySearch({
  maxResults: 5,
  topic: "general",
});
const tools= [tool];
const toolNode = new ToolNode(tools)


//Memory saver is needed to save the previous conversation so Agent will have context about chat
const checkPointer = new MemorySaver()


//this is how we cnfigure our llm
const llm = new ChatGroq({
  // apiKey: process.env.GROQ_API_KEY,
  model: "openai/gpt-oss-120b",
  // temreature: 2,
  // maxTokens: 500,
}).bindTools(tools)


//For basic state management for complex state management we use MessagesAnnotation
// const state = Annotation.Root({
//   prompt: Annotation,
//   aiMsg: Annotation,
// })


//Calling the configure llm
const callLLM = async (state) => {
  const response =await llm.invoke([
    {
      role: "system",
      content: "you are an ai assistent and your name is jarvis, if you are dont know the answer then use relevant tools"
    }, 
    ...state.messages
  ])
  return { messages:[response] }
}

//Adding condition for configure conditional nodes
const shouldContinue = async(state) => {
  const lastMessage = state.messages[state.messages.length-1];
  if (lastMessage.tool_calls.length>0) {
     return "tools";
  } else{
    return "__end__"
  }
}


//Initialize langGraph with edges, node, conditional nodes
const graph = new StateGraph(MessagesAnnotation)
.addNode("agent", callLLM)
.addNode("tools", toolNode)
.addEdge("__start__", "agent")
.addEdge("agent", "__end__")
.addEdge("tools", "agent")
.addConditionalEdges("agent", shouldContinue)
  .compile({
    checkpointer: checkPointer
  });



//Endpoint to test our agent
app.post("/ai", async (req, res) => {
      const {input} = req.body;
      const response = await graph.invoke({messages:[
        {
          role: "user", 
          content: input
        }
      ]},
      {configurable: {thread_id:"user123"}}
    )
    res.status(200).json({"ai": response.messages[response.messages.length-1].content});
});



//Listening Port
app.listen(PORT, ()=> {
    console.log(`Server is running on port ${PORT}.`)
})