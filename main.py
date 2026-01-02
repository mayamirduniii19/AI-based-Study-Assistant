import os
import random
from retriever.retriever import Retriever
from llm.llm_agent import LLMResponder
from quiz_generator.question_generator import generate_questions
from quiz_generator.quiz_runner import run_quiz

def main():
    print("\n🎓 Welcome to the Student RAG Assistant\n")

    student_folder = "student_uploads/"
    if not os.path.exists(student_folder) or not os.listdir(student_folder):
        print("⚠️ No files found in 'student_uploads/'. Please upload a PDF first.")
        return

    retriever = Retriever()
    retriever.build_index_for_student(student_folder)

    llm = LLMResponder()

    quiz_structure = {
        "easy": 5,
        "medium": 5,
        "hard": 3
    }

    while True:
        print("\nChoose an option:")
        print("1️⃣  Ask a Question")
        print("2️⃣  Generate Summary")
        print("3️⃣  Create a Quiz (Rule-Based)")
        print("4️⃣  Exit")

        choice = input("Enter choice (1/2/3/4): ").strip()

        if choice == "1":
            query = input("\n🧩 Enter your question: ")
            retrieved_results = retriever.retrieve(query)
            if not retrieved_results:
                print("\n💬 Answer:\nI'm sorry, but I couldn't find any information on that topic...")
            else:
                context_chunks = [result[0] for result in retrieved_results]
                answer = llm.generate_answer(query, context_chunks)
                print("\n💬 Answer:\n", answer)

        elif choice == "2":
            if not retriever.document_texts:
                print("❌ No documents have been loaded to summarize.")
                continue

            print("\nWhich document would you like to summarize?")
            doc_list = list(retriever.document_texts.keys())
            for i, doc_name in enumerate(doc_list, 1):
                print(f"  {i}. {doc_name}")
            print(f"  {len(doc_list) + 1}. All Documents")

            try:
                sub_choice = int(input("Enter your choice: "))
                if sub_choice < 1 or sub_choice > len(doc_list) + 1:
                    print("❌ Invalid choice. Please try again.")
                    continue
            except ValueError:
                print("❌ Please enter a number.")
                continue

            text_to_summarize = ""
            if sub_choice <= len(doc_list):
                chosen_doc = doc_list[sub_choice - 1]
                text_to_summarize = retriever.document_texts[chosen_doc]
                print(f"\n🧠 Generating summary for {chosen_doc}...")
            else:
                text_to_summarize = "\n---\n".join(retriever.document_texts.values())
                print("\n🧠 Generating summary for All Documents...")
            
            # ⬇️ UPDATED: Call the dedicated summary function
            summary = llm.generate_summary(text_to_summarize)
            
            print("\n📝 Summary:\n", summary)
        
        elif choice == "3":
            print("\n--- Rule-Based Quiz Generator ---")
            quiz_topic = input("Enter a topic to generate a quiz from (e.g., 'ensemble learning'): ")

            if not quiz_topic:
                print("❌ Please specify a topic for the quiz.")
                continue

            retrieved_results = retriever.retrieve(quiz_topic, top_k=5)
            
            if not retrieved_results:
                print(f"❌ No relevant information found for '{quiz_topic}'. Try a different topic.")
                continue

            text_for_quiz = " ".join([result[0] for result in retrieved_results])
            
            print(f"\n⚙️ Generating quiz from the text on '{quiz_topic}'...")
            
            quiz_questions = generate_questions(text_for_quiz, quiz_structure, retriever.model)
            
            if quiz_questions:
                run_quiz(quiz_questions)
            else:
                print("❌ Could not generate a sufficient number of questions from the provided text.")

        elif choice == "4":
            print("\n👋 Exiting. See you next time!")
            break

        else:
            print("❌ Invalid choice. Try again.")

if __name__ == "__main__":
    main()