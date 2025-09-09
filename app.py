from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import threading
import asyncio
import json
from datetime import datetime
import os

# Import your existing agent
from voice_agent import VoiceControlledWebAgent

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# Global agent instance
agent = None
agent_thread = None
is_agent_running = False

class WebSocketVoiceInterface:
    """Modified voice interface that communicates via WebSocket"""
    def __init__(self, socketio):
        self.socketio = socketio
        self.listening = False
        
    def listen(self):
        """Wait for voice command from frontend"""
        # This will be handled by WebSocket events
        return ""
        
    def speak(self, text):
        """Send speech to frontend via WebSocket"""
        self.socketio.emit('agent_speak', {'text': text})
        print(f"🤖 Agent: {text}")
        
    def detect_wake_word(self, text):
        return "agent" in text.lower()

class WebVoiceControlledAgent(VoiceControlledWebAgent):
    """Modified agent that works with WebSocket communication"""
    def __init__(self, socketio):
        super().__init__()
        self.voice = WebSocketVoiceInterface(socketio)
        self.socketio = socketio
        self.command_queue = asyncio.Queue()
        self.running = False
        
    async def process_command(self, command):
        """Process a single command from the frontend"""
        try:
            instruction = command.strip()
            
            self.socketio.emit('log_message', {
                'message': f'⚡ Executing: "{instruction}"',
                'type': 'info'
            })
            
            if "exit" in instruction or "stop" in instruction:
                self.running = False
                return False
                
            # Handle searches
            if await self.handle_search(instruction):
                return True
                
            # Handle open site
            url = self.extract_url_from_instruction(instruction)
            if url:
                self.voice.speak(f"Opening {url}")
                await self.page.goto(url)
                self.socketio.emit('command_success', {'action': 'navigate', 'target': url})
                return True
                
            # Handle scroll commands
            if "scroll down" in instruction:
                await self.page.mouse.wheel(0, 500)
                self.voice.speak("Scrolled down.")
                self.socketio.emit('command_success', {'action': 'scroll', 'direction': 'down'})
                return True
                
            if "scroll up" in instruction:
                await self.page.mouse.wheel(0, -500)
                self.voice.speak("Scrolled up.")
                self.socketio.emit('command_success', {'action': 'scroll', 'direction': 'up'})
                return True
                
            # Handle reload
            if "reload" in instruction or "refresh" in instruction:
                await self.page.reload()
                self.voice.speak("Page reloaded.")
                self.socketio.emit('command_success', {'action': 'reload'})
                return True
                
            # Handle click commands
            if self.is_click_command(instruction):
                success = await self.find_and_click_element(instruction)
                if success:
                    self.socketio.emit('command_success', {'action': 'click', 'target': instruction})
                else:
                    self.socketio.emit('command_error', {'message': 'Could not find element'})
                return success
                
            # Handle typing
            if "type" in instruction and " in " in instruction:
                parts = instruction.split(" in ")
                if len(parts) == 2:
                    text_to_type = parts[0].replace("type", "").strip()
                    target_field = parts[1].strip()
                    
                    if await self.find_and_click_element(f"click on {target_field}"):
                        await asyncio.sleep(0.5)
                        await self.page.keyboard.type(text_to_type)
                        self.voice.speak(f"Typed {text_to_type}")
                        self.socketio.emit('command_success', {'action': 'type', 'text': text_to_type})
                        return True
                        
            # Fallback
            self.voice.speak(f"I heard: {instruction}. Try commands like 'click on button name', 'open website', or 'search something'.")
            return True
            
        except Exception as e:
            error_msg = f"Error executing command: {str(e)}"
            self.socketio.emit('log_message', {'message': error_msg, 'type': 'error'})
            self.voice.speak("Sorry, there was an error executing that command.")
            return False
    
    async def run_agent(self):
        """Main agent loop that processes commands from queue"""
        try:
            await self.setup_browser()
            self.running = True
            self.voice.speak("Agent online. Ready for commands.")
            
            self.socketio.emit('agent_started', {'status': 'success'})
            
            while self.running:
                try:
                    # Wait for command with timeout
                    command = await asyncio.wait_for(self.command_queue.get(), timeout=1.0)
                    await self.process_command(command)
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    self.socketio.emit('log_message', {
                        'message': f'Error in agent loop: {str(e)}',
                        'type': 'error'
                    })
                    
        except Exception as e:
            self.socketio.emit('agent_error', {'message': str(e)})
        finally:
            if self.browser:
                await self.browser.close()
            self.socketio.emit('agent_stopped', {})

def run_agent_in_thread(socketio):
    """Run the agent in a separate thread"""
    global agent
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    agent = WebVoiceControlledAgent(socketio)
    loop.run_until_complete(agent.run_agent())

@app.route('/')
def index():
    """Serve the main HTML page"""
    with open('voice_agent_frontend.html', 'r') as f:
        html_content = f.read()
    return render_template_string(html_content)

@socketio.on('connect')
def handle_connect():
    """Handle client connection"""
    emit('connected', {'status': 'Connected to agent server'})
    
@socketio.on('disconnect')
def handle_disconnect():
    """Handle client disconnection"""
    global agent, is_agent_running
    if is_agent_running and agent:
        agent.running = False
        is_agent_running = False

@socketio.on('start_agent')
def handle_start_agent():
    """Start the voice agent"""
    global agent_thread, is_agent_running
    
    if is_agent_running:
        emit('agent_error', {'message': 'Agent is already running'})
        return
        
    try:
        is_agent_running = True
        agent_thread = threading.Thread(target=run_agent_in_thread, args=(socketio,))
        agent_thread.daemon = True
        agent_thread.start()
        
        emit('log_message', {
            'message': '🚀 Starting voice agent...',
            'type': 'success'
        })
        
    except Exception as e:
        is_agent_running = False
        emit('agent_error', {'message': f'Failed to start agent: {str(e)}'})

@socketio.on('stop_agent')
def handle_stop_agent():
    """Stop the voice agent"""
    global agent, is_agent_running
    
    if not is_agent_running:
        emit('agent_error', {'message': 'Agent is not running'})
        return
        
    try:
        if agent:
            agent.running = False
        is_agent_running = False
        
        emit('log_message', {
            'message': '⏹️ Stopping voice agent...',
            'type': 'warning'
        })
        emit('agent_stopped', {})
        
    except Exception as e:
        emit('agent_error', {'message': f'Error stopping agent: {str(e)}'})

@socketio.on('execute_command')
def handle_execute_command(data):
    """Execute a command through the agent"""
    global agent, is_agent_running
    
    if not is_agent_running or not agent:
        emit('agent_error', {'message': 'Agent is not running'})
        return
        
    command = data.get('command', '').strip()
    if not command:
        emit('agent_error', {'message': 'Empty command'})
        return
    
    try:
        # Add command to the agent's queue
        asyncio.run_coroutine_threadsafe(
            agent.command_queue.put(command),
            agent_thread._target.__globals__.get('loop', asyncio.get_event_loop())
        )
        
        emit('log_message', {
            'message': f'🗣️ Command received: "{command}"',
            'type': 'voice'
        })
        
    except Exception as e:
        emit('agent_error', {'message': f'Error queuing command: {str(e)}'})

@socketio.on('voice_command')
def handle_voice_command(data):
    """Handle voice command from frontend"""
    handle_execute_command(data)

if __name__ == '__main__':
    print("🤖 Voice Web Agent Server Starting...")
    print("📡 Server will be available at http://localhost:5000")
    print("🎤 Make sure to allow microphone permissions in your browser")
    
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)