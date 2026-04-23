import { useState, useEffect } from 'react';
import './App.css';

function App() {
  const [inputText, setInputText] = useState("I deposit money in the bank");
  const [languages, setLanguages] = useState({});
  const [selectedLang, setSelectedLang] = useState("es");
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);

  // Fetch languages from Python backend when the page loads
  useEffect(() => {
    fetch("http://localhost:5000/api/languages")
      .then(res => res.json())
      .then(data => setLanguages(data))
      .catch(err => console.error("Error fetching languages:", err));
  }, []);

  const runPipeline = async () => {
    setLoading(true);
    try {
      const response = await fetch("http://localhost:5000/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: inputText, target_lang: selectedLang })
      });
      const data = await response.json();
      setResults(data);
    } catch (error) {
      console.error("Pipeline error:", error);
    }
    setLoading(false);
  };

  return (
    <div className="container">
      <h1>🌉 LinguaBridge: Monolithic NLP Engine</h1>
      <p>A full-stack implementation analyzing Lexical, Syntactic, and Semantic layers.</p>
      
      <div className="input-group">
        <input 
          type="text" 
          value={inputText} 
          onChange={(e) => setInputText(e.target.value)} 
          placeholder="Type a sentence..."
        />
        <select value={selectedLang} onChange={(e) => setSelectedLang(e.target.value)}>
          {Object.entries(languages).map(([name, code]) => (
            <option key={code} value={code}>{name}</option>
          ))}
        </select>
        <button onClick={runPipeline} disabled={loading}>
          {loading ? "Processing..." : "Run NLP Pipeline"}
        </button>
      </div>

      {results && (
        <div className="results-panel">
          <h2>🎯 Final Translation</h2>
          <div className="translation-box">{results.Translation}</div>

          <h2>⚙️ Pipeline Analysis</h2>
          <div className="analysis-grid">
            <div className="card">
              <h3>Unit 1: Lexical</h3>
              <p><strong>Tokens:</strong> {results.Tokens.join(", ")}</p>
              <p><strong>Lemmas:</strong> {results.Lemmas.join(", ")}</p>
            </div>
            
            <div className="card">
              <h3>Unit 2: Syntax (CFG)</h3>
              <p className={results.Unit2_CFG ? "success" : "error"}>
                {results.Unit2_CFG ? "✅ Validated Structure" : "❌ Unrecognized Structure"}
              </p>
            </div>

            <div className="card">
              <h3>Unit 3: Semantics (Lesk)</h3>
              <ul>
                {results.Tokens.map((token, index) => (
                  <li key={index}><strong>{token}:</strong> {results.Unit3_Disambiguation[index]}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;