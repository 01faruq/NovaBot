import json
import sys
from config import client, MODEL_NAME, SYSTEM_INSTRUCTIONS
from memory import ConversationMemory
from tools import TOOL_SCHEMAS, AVAILABLE_TOOLS


def run_agent_turn(
    memory: ConversationMemory,
    max_tool_rounds: int = 4,
    debug: bool = False,
) -> str:
    """Executes the Responses API loop until the model produces a final text reply."""
    # I use a bounded for-loop instead of while True so a malfunctioning tool or
    # confused model can never trap the application in an infinite billing loop.
    for round_num in range(1, max_tool_rounds + 1):
        response = client.responses.create(
            model=MODEL_NAME,
            instructions=SYSTEM_INSTRUCTIONS,
            input=memory.get_history(),
            tools=TOOL_SCHEMAS,
            temperature=0.2,  # I keep temperature low to minimize hallucination on policy facts.
            store=False,      # I manage history explicitly in Python for cross-provider portability.
        )

        tool_calls = [item for item in response.output if item.type == "function_call"]

        # If the model did not request any tools, I record its final message and exit the loop.
        if not tool_calls:
            final_text = response.output_text
            memory.add_assistant_message(final_text)
            return final_text

        # I execute each requested tool call and append both the call and its output
        # to memory so the model can synthesize a grounded answer on the next round.
        for call in tool_calls:
            memory.add_raw_item({
                "type": "function_call",
                "call_id": call.call_id,
                "name": call.name,
                "arguments": call.arguments,
            })

            if debug:
                print(f"\n[DEBUG Round {round_num}] Tool -> {call.name}({call.arguments})")

            func = AVAILABLE_TOOLS.get(call.name)
            if func is None:
                result = json.dumps({"error": f"Unknown tool '{call.name}'."})
            else:
                try:
                    args = json.loads(call.arguments or "{}")
                    result = func(**args)
                except Exception as exc:
                    # I catch execution errors and feed them back to the model so it
                    # can recover gracefully instead of crashing the CLI session.
                    result = json.dumps({"error": str(exc)})

            if debug:
                print(f"[DEBUG Round {round_num}] Result -> {result}\n")

            memory.add_raw_item({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": str(result),
            })

    return "I could not complete the search within the allowed steps. Please rephrase your question."


def start_chat(debug: bool = False):
    memory = ConversationMemory(max_items=12)
    mode_label = " [DEBUG MODE]" if debug else ""
    print(f"Hi! I'm NovaBot{mode_label}, your NovaPay internal policy assistant.")
    print("Ask me about HR benefits, remote work, or security rules (type 'quit' to exit).")

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"stop", "quit", "exit", ""}:
            break

        memory.add_user_message(user_input)
        print("Thinking...", end="\r", flush=True)
        answer = run_agent_turn(memory, debug=debug)
        print(f"NovaBot: {answer}")


if __name__ == "__main__":
    # I support an optional --debug flag so I can inspect live tool calls and cosine
    # distances during technical interviews without cluttering normal chat output.
    debug_enabled = "--debug" in sys.argv
    start_chat(debug=debug_enabled)