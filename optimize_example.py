import os
import dspy
from dotenv import load_dotenv

load_dotenv()

lm = dspy.LM(
    "openai/deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    api_base="https://api.deepseek.com",
)
dspy.configure(lm=lm)


# =============================================================
# STEP 1: Define your module (the "app")
# =============================================================
# Simple task: given a question, produce a short factual answer.
qa = dspy.ChainOfThought("question -> answer")


# =============================================================
# STEP 2: Create a dataset (examples with correct answers)
# =============================================================
# trainset = used by the optimizer to learn from
# devset   = used to evaluate (like a test set)

trainset = [
    dspy.Example(question="What is the capital of France?", answer="Paris").with_inputs("question"),
    dspy.Example(question="What is the chemical symbol for water?", answer="H2O").with_inputs("question"),
    dspy.Example(question="Who wrote Romeo and Juliet?", answer="William Shakespeare").with_inputs("question"),
    dspy.Example(question="What planet is closest to the Sun?", answer="Mercury").with_inputs("question"),
    dspy.Example(question="What is the speed of light?", answer="299,792,458 meters per second").with_inputs("question"),
    dspy.Example(question="What year did World War II end?", answer="1945").with_inputs("question"),
    dspy.Example(question="What is the largest ocean?", answer="Pacific Ocean").with_inputs("question"),
    dspy.Example(question="What gas do plants absorb?", answer="Carbon dioxide").with_inputs("question"),
]

devset = [
    dspy.Example(question="What is the tallest mountain?", answer="Mount Everest").with_inputs("question"),
    dspy.Example(question="Who painted the Mona Lisa?", answer="Leonardo da Vinci").with_inputs("question"),
    dspy.Example(question="What is the smallest prime number?", answer="2").with_inputs("question"),
    dspy.Example(question="What is the boiling point of water?", answer="100 degrees Celsius").with_inputs("question"),
]


# =============================================================
# STEP 3: Define a metric (how to score the output)
# =============================================================
# Simple check: does the predicted answer contain the key answer?
# e.g. if expected="Paris", and pred="The capital is Paris.", that's correct.
answer_metric = dspy.evaluate.answer_exact_match


# =============================================================
# STEP 4: Evaluate BEFORE optimization
# =============================================================
print("=" * 60)
print("BEFORE OPTIMIZATION")
print("=" * 60)

evaluator = dspy.Evaluate(devset=devset, num_threads=5, display_progress=True, display_table=5)
before_score = evaluator(qa, metric=answer_metric)
print(f"\nScore before optimization: {before_score}%")


# =============================================================
# STEP 5: Optimize! (the self-improving part)
# =============================================================
# MIPROv2 will:
#   1. Bootstrap: run your module, collect good traces
#   2. Propose: use LLM to draft better instructions
#   3. Search: try combinations of instructions + examples, pick the best
print("\n" + "=" * 60)
print("OPTIMIZING WITH MIPROv2...")
print("=" * 60)

optimizer = dspy.MIPROv2(
    metric=answer_metric,
    auto="light",  # "light" = fewer trials (cheap), "medium"/"heavy" for more
)
optimized_qa = optimizer.compile(qa, trainset=trainset, valset=devset)


# =============================================================
# STEP 6: Evaluate AFTER optimization
# =============================================================
print("\n" + "=" * 60)
print("AFTER OPTIMIZATION")
print("=" * 60)

after_score = evaluator(optimized_qa, metric=answer_metric)
print(f"\nScore after optimization: {after_score}%")


# =============================================================
# STEP 7: Compare what changed
# =============================================================
print("\n" + "=" * 60)
print("WHAT THE OPTIMIZER DID")
print("=" * 60)

# Show the optimized instructions (MIPROv2 rewrites these!)
instructions = optimized_qa.predict.signature.instructions
print(f"\nOptimized instructions:\n  \"{instructions}\"")

# Show the few-shot demos
demos = optimized_qa.predict.demos
print(f"\nFew-shot demos ({len(demos)} total):")
for i, demo in enumerate(demos):
    print(f"\n  Demo {i+1}:")
    print(f"    Question: {demo.get('question', 'N/A')}")
    print(f"    Answer:   {demo.get('answer', 'N/A')}")


# =============================================================
# STEP 8: Save for production
# =============================================================
optimized_qa.save("prompts/optimized_qa.json")
print("\nSaved optimized prompts to prompts/optimized_qa.json")
print("In production, you'd do: qa.load('prompts/optimized_qa.json')")
