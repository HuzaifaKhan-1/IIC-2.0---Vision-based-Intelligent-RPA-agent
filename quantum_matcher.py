
import pennylane as qml
import numpy as np
import torch
from sentence_transformers import util
from sklearn.preprocessing import normalize
import warnings
warnings.filterwarnings("ignore")

class QuantumKernelMatcher:
    """Quantum-enhanced semantic matcher using hybrid classical+quantum similarity"""
    
    def __init__(self, n_qubits=4, n_layers=2):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        # Initialize quantum device
        self.dev = qml.device('default.qubit', wires=n_qubits)
        
        # Initialize quantum circuit parameters
        np.random.seed(42)  # For reproducible results
        self.params = np.random.random((n_layers, n_qubits, 3)) * 2 * np.pi
        
        # Create quantum circuit
        self.quantum_kernel = qml.QNode(self._quantum_circuit, self.dev)
        
    def _quantum_circuit(self, x1, x2, params):
        """Quantum circuit for computing similarity between two embeddings"""
        
        # Normalize and scale inputs to [0, π]
        x1_scaled = np.arctan(x1) + np.pi/2
        x2_scaled = np.arctan(x2) + np.pi/2
        
        # Encode first embedding
        for i in range(min(len(x1_scaled), self.n_qubits)):
            qml.RY(x1_scaled[i], wires=i)
            
        # Add entanglement layers
        for layer in range(self.n_layers):
            # Parameterized gates
            for i in range(self.n_qubits):
                qml.Rot(params[layer, i, 0], params[layer, i, 1], params[layer, i, 2], wires=i)
            
            # Entangling gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
        
        # Encode second embedding with different rotation
        for i in range(min(len(x2_scaled), self.n_qubits)):
            qml.RZ(x2_scaled[i], wires=i)
            
        # Measurement - return expectation value of Pauli-Z on all qubits
        return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]
    
    def quantum_similarity(self, embedding1, embedding2):
        """Compute quantum kernel similarity between two embeddings"""
        try:
            # Convert tensors to numpy if needed
            if torch.is_tensor(embedding1):
                embedding1 = embedding1.cpu().numpy()
            if torch.is_tensor(embedding2):
                embedding2 = embedding2.cpu().numpy()
            
            # Flatten embeddings
            emb1 = embedding1.flatten()
            emb2 = embedding2.flatten()
            
            # Normalize embeddings
            emb1 = normalize(emb1.reshape(1, -1))[0]
            emb2 = normalize(emb2.reshape(1, -1))[0]
            
            # Take first few dimensions to fit quantum circuit
            emb1 = emb1[:self.n_qubits] if len(emb1) > self.n_qubits else np.pad(emb1, (0, max(0, self.n_qubits - len(emb1))))
            emb2 = emb2[:self.n_qubits] if len(emb2) > self.n_qubits else np.pad(emb2, (0, max(0, self.n_qubits - len(emb2))))
            
            # Run quantum circuit
            measurements = self.quantum_kernel(emb1, emb2, self.params)
            
            # Convert measurements to similarity score
            # Higher absolute values indicate higher similarity
            similarity = np.mean(np.abs(measurements))
            
            # Normalize to [0, 1] range
            similarity = (similarity + 1) / 2
            
            return float(similarity)
            
        except Exception as e:
            print(f"Quantum similarity error: {e}")
            return 0.5  # Fallback neutral similarity
    
    def hybrid_match(self, instruction_embedding, element_embeddings, 
                    classical_weight=0.6, quantum_weight=0.4, threshold=0.4):
        """
        Hybrid classical+quantum matching with weighted combination
        
        Args:
            instruction_embedding: Embedding of the instruction
            element_embeddings: List/tensor of element embeddings
            classical_weight: Weight for classical similarity (0-1)
            quantum_weight: Weight for quantum similarity (0-1)
            threshold: Minimum score threshold for matching
        """
        
        # Compute classical cosine similarities
        classical_scores = util.pytorch_cos_sim(instruction_embedding, element_embeddings)[0]
        classical_scores = classical_scores.cpu().numpy()
        
        # Compute quantum similarities
        quantum_scores = []
        for i, element_embedding in enumerate(element_embeddings):
            q_sim = self.quantum_similarity(instruction_embedding, element_embedding)
            quantum_scores.append(q_sim)
        
        quantum_scores = np.array(quantum_scores)
        
        # Hybrid scoring: weighted combination
        hybrid_scores = (classical_weight * classical_scores + 
                        quantum_weight * quantum_scores)
        
        # Find best match
        best_idx = np.argmax(hybrid_scores)
        best_score = hybrid_scores[best_idx]
        
        # Check if above threshold
        if best_score > threshold:
            return {
                'best_idx': int(best_idx),
                'best_score': float(best_score),
                'classical_scores': classical_scores.tolist(),
                'quantum_scores': quantum_scores.tolist(),
                'hybrid_scores': hybrid_scores.tolist()
            }
        else:
            return {
                'best_idx': None,
                'best_score': None,
                'classical_scores': classical_scores.tolist(),
                'quantum_scores': quantum_scores.tolist(),
                'hybrid_scores': hybrid_scores.tolist()
            }

class EnhancedSemanticMatcher:
    """Enhanced semantic matcher with quantum kernel capability"""
    
    def __init__(self, use_quantum=True):
        self.use_quantum = use_quantum
        if use_quantum:
            self.quantum_matcher = QuantumKernelMatcher()
    
    def match(self, instruction_embedding, element_embeddings, threshold=0.4):
        """Enhanced matching with quantum kernel similarity"""
        
        if self.use_quantum and len(element_embeddings) > 0:
            # Use hybrid quantum+classical matching
            result = self.quantum_matcher.hybrid_match(
                instruction_embedding, element_embeddings, threshold=threshold
            )
            return result['best_idx'], result['best_score']
        else:
            # Fallback to classical matching
            cos_scores = util.pytorch_cos_sim(instruction_embedding, element_embeddings)[0]
            best_score, best_idx = torch.max(cos_scores, dim=0)
            if best_score > threshold:
                return best_idx.item(), best_score.item()
            return None, None
    
    def match_with_detailed_scores(self, instruction_embedding, element_embeddings, threshold=0.4):
        """Return detailed scoring information for analysis"""
        
        if self.use_quantum and len(element_embeddings) > 0:
            result = self.quantum_matcher.hybrid_match(
                instruction_embedding, element_embeddings, threshold=threshold
            )
            return result
        else:
            # Classical only
            cos_scores = util.pytorch_cos_sim(instruction_embedding, element_embeddings)[0]
            cos_scores_list = cos_scores.cpu().numpy().tolist()
            best_idx = np.argmax(cos_scores_list) if cos_scores_list else None
            best_score = cos_scores_list[best_idx] if best_idx is not None else None
            
            return {
                'best_idx': int(best_idx) if best_idx is not None and best_score > threshold else None,
                'best_score': float(best_score) if best_score and best_score > threshold else None,
                'classical_scores': cos_scores_list,
                'quantum_scores': [],
                'hybrid_scores': cos_scores_list
            }

def demo_quantum_matching():
    """Demo function to showcase quantum-enhanced matching"""
    
    print("🚀 Quantum-Enhanced RPA Agent Matching Demo")
    print("=" * 50)
    
    from sentence_transformers import SentenceTransformer
    
    # Initialize components
    model = SentenceTransformer("all-MiniLM-L6-v2")
    classical_matcher = EnhancedSemanticMatcher(use_quantum=False)
    quantum_matcher = EnhancedSemanticMatcher(use_quantum=True)
    
    # Test case: ambiguous UI elements
    instruction = "Click Login"
    elements = ["Login", "Log in", "Sign in", "Register", "Sign up"]
    
    print(f"🎯 Instruction: '{instruction}'")
    print(f"🔍 Available elements: {elements}")
    print()
    
    # Encode instruction and elements
    instruction_embedding = model.encode(instruction, convert_to_tensor=True)
    element_embeddings = model.encode(elements, convert_to_tensor=True)
    
    # Classical matching
    print("📊 Classical Cosine Similarity Results:")
    classical_result = classical_matcher.match_with_detailed_scores(
        instruction_embedding, element_embeddings
    )
    
    for i, (element, score) in enumerate(zip(elements, classical_result['classical_scores'])):
        print(f"   {element:12} -> {score:.4f}")
    
    classical_choice = classical_result['best_idx']
    if classical_choice is not None:
        print(f"   ✅ Classical choice: '{elements[classical_choice]}' (score: {classical_result['best_score']:.4f})")
    else:
        print(f"   ❌ Classical: No match found")
    
    print()
    
    # Quantum-enhanced matching
    print("⚛️  Quantum-Enhanced Similarity Results:")
    quantum_result = quantum_matcher.match_with_detailed_scores(
        instruction_embedding, element_embeddings
    )
    
    print("   Classical | Quantum  | Hybrid   | Element")
    print("   --------- | -------- | -------- | -------")
    for i, element in enumerate(elements):
        classical_score = quantum_result['classical_scores'][i]
        quantum_score = quantum_result['quantum_scores'][i]
        hybrid_score = quantum_result['hybrid_scores'][i]
        print(f"   {classical_score:8.4f} | {quantum_score:8.4f} | {hybrid_score:8.4f} | {element}")
    
    quantum_choice = quantum_result['best_idx']
    if quantum_choice is not None:
        print(f"   ✅ Quantum choice: '{elements[quantum_choice]}' (hybrid score: {quantum_result['best_score']:.4f})")
    else:
        print(f"   ❌ Quantum: No match found")
    
    print()
    print("🧠 Analysis:")
    
    if classical_choice is not None and quantum_choice is not None:
        if classical_choice == quantum_choice:
            print(f"   Both methods chose '{elements[classical_choice]}' - Strong consensus!")
        else:
            print(f"   Classical chose '{elements[classical_choice]}', Quantum chose '{elements[quantum_choice]}'")
            print(f"   Quantum method provided different perspective on similarity.")
    
    # Show quantum advantage scenario
    print("\n🔬 Quantum Advantage Analysis:")
    classical_scores = classical_result['classical_scores']
    quantum_scores = quantum_result['quantum_scores']
    
    # Check if classical scores are very close (ambiguous)
    classical_std = np.std(classical_scores[:3])  # Check first 3 login-related options
    if classical_std < 0.05:
        print(f"   Classical scores are very close (std: {classical_std:.4f}) - Ambiguous case!")
        print(f"   Quantum kernel helps differentiate with scores: {quantum_scores[:3]}")
    else:
        print(f"   Classical scores have good separation (std: {classical_std:.4f})")
    
    return quantum_choice, elements[quantum_choice] if quantum_choice is not None else None

if __name__ == "__main__":
    demo_quantum_matching()
