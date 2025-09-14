
#!/usr/bin/env python3
"""
Quantum-Enhanced RPA Agent Demo
Demonstrates hybrid classical+quantum similarity matching for UI element selection
"""

import asyncio
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from quantum_matcher import demo_quantum_matching
from enhanced_automation_agent import VoiceControlledWebAgent

async def run_full_agent_demo():
    """Run the full voice-controlled web agent with quantum enhancement"""
    print("\n" + "="*60)
    print("🤖 QUANTUM-ENHANCED VOICE-CONTROLLED WEB AGENT")
    print("="*60)
    print()
    print("Features:")
    print("• Quantum kernel similarity matching")
    print("• Hybrid classical + quantum scoring")
    print("• Voice-controlled web automation")
    print("• Advanced OCR and vision capabilities")
    print()
    
    choice = input("Run full web agent? (y/N): ").lower().strip()
    
    if choice == 'y' or choice == 'yes':
        print("\n🚀 Starting Quantum-Enhanced Web Agent...")
        print("Note: This will open a browser window and enable voice control.")
        print("Say 'agent' followed by commands like:")
        print("  • 'open YouTube'")
        print("  • 'search cats on Google'") 
        print("  • 'click on sign in button'")
        print()
        
        # Initialize quantum-enhanced agent
        agent = VoiceControlledWebAgent(use_quantum=True)
        await agent.run()
    else:
        print("👋 Demo completed. Use 'python enhanced_automation_agent.py' to run the full agent.")

def run_quantum_demo():
    """Run the quantum matching demonstration"""
    print("🧪 QUANTUM MATCHING DEMONSTRATION")
    print("-" * 40)
    
    try:
        chosen_element_idx, chosen_element = demo_quantum_matching()
        
        print("\n" + "="*50)
        print("✨ QUANTUM DEMO SUMMARY")
        print("="*50)
        
        if chosen_element:
            print(f"🎯 Final Agent Choice: '{chosen_element}'")
            print("✅ Quantum-enhanced matching completed successfully!")
        else:
            print("❌ No suitable match found")
        
        print("\nKey Benefits of Quantum Enhancement:")
        print("• Better disambiguation of similar UI elements")
        print("• Improved matching for ambiguous cases") 
        print("• Hybrid scoring combines classical and quantum insights")
        print("• Runs locally on Replit without external quantum hardware")
        
    except Exception as e:
        print(f"❌ Demo error: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main entry point for the quantum-enhanced RPA demo"""
    print("🚀 Welcome to the Quantum-Enhanced RPA Agent!")
    print()
    print("This project demonstrates:")
    print("1. Quantum kernel similarity matching for UI elements")
    print("2. Hybrid classical + quantum scoring algorithms") 
    print("3. Voice-controlled web automation with quantum intelligence")
    print()
    
    try:
        # Run quantum matching demo first
        run_quantum_demo()
        
        # Option to run full agent
        if __name__ == "__main__":
            print("\n" + "-"*50)
            asyncio.run(run_full_agent_demo())
            
    except KeyboardInterrupt:
        print("\n👋 Demo interrupted by user. Goodbye!")
    except Exception as e:
        print(f"\n💥 Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
