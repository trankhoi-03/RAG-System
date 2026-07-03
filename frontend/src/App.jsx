import { useState } from 'react';
import { Search, BookOpen, Cpu, AlertCircle, Filter } from 'lucide-react';

function App() {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState(''); // NEW: State for the selected category
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  // Define the available categories (Must match what you inserted into PostgreSQL)
  const categories = [
    { value: '', label: 'All Categories' },
    { value: 'General Knowledge', label: 'General Knowledge (Wiki)' },
    { value: 'Sports', label: 'Sports' },
    { value: 'Literature', label: 'Literature' }
  ];

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const response = await fetch('http://127.0.0.1:8000/ask', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        // NEW: We now send both the question and the selected category to FastAPI
        body: JSON.stringify({ 
          question: query,
          category: category 
        }),
      });

      if (!response.ok) {
        throw new Error(`Server responded with status ${response.status}`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || 'Failed to connect to the backend API.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: '900px', margin: '0 auto', padding: '40px 20px', fontFamily: 'system-ui, sans-serif' }}>
      <header style={{ marginBottom: '40px', textAlign: 'center' }}>
        <h1 style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '12px', fontSize: '2.5rem', color: '#1a202c' }}>
          <Cpu size={40} /> Enterprise Knowledge Explorer
        </h1>
        <p style={{ color: '#4a5568' }}>Hybrid Search • Cross-Encoder Reranking • Metadata Routing</p>
      </header>

      {/* Search Input Form */}
      <form onSubmit={handleSearch} style={{ display: 'flex', gap: '12px', marginBottom: '30px', flexWrap: 'wrap' }}>
        
        {/* NEW: Category Dropdown */}
        <div style={{ display: 'flex', alignItems: 'center', backgroundColor: '#f1f5f9', borderRadius: '8px', padding: '0 12px', border: '1px solid #cbd5e1' }}>
          <Filter size={18} color="#64748b" />
          <select
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            style={{ padding: '14px 10px', fontSize: '1rem', backgroundColor: 'transparent', border: 'none', outline: 'none', cursor: 'pointer', color: '#334155' }}
          >
            {categories.map((cat) => (
              <option key={cat.value} value={cat.value}>
                {cat.label}
              </option>
            ))}
          </select>
        </div>

        {/* Search Bar */}
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask a question about your documents..."
          style={{ flex: 1, minWidth: '300px', padding: '14px 20px', fontSize: '1rem', borderRadius: '8px', border: '1px solid #cbd5e1', outline: 'none' }}
        />

        {/* Submit Button */}
        <button
          type="submit"
          disabled={loading}
          style={{ padding: '14px 32px', fontSize: '1rem', borderRadius: '8px', border: 'none', backgroundColor: '#3b82f6', color: 'white', cursor: 'pointer', fontWeight: '600', display: 'flex', alignItems: 'center', gap: '8px' }}
        >
          {loading ? 'Searching...' : <><Search size={20} /> Search</>}
        </button>
      </form>

      {/* Error Message Section */}
      {error && (
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px', backgroundColor: '#fee2e2', color: '#991b1b', padding: '16px', borderRadius: '8px', marginBottom: '20px' }}>
          <AlertCircle size={20} />
          <span><strong>Error:</strong> {error}</span>
        </div>
      )}

      {/* Results Container */}
      {result && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
          {/* AI Generated Answer */}
          <section style={{ backgroundColor: '#f8fafc', padding: '24px', borderRadius: '12px', border: '1px solid #e2e8f0', boxShadow: '0 4px 6px -1px rgb(0 0 0 / 0.1)' }}>
            <h2 style={{ fontSize: '1.25rem', marginTop: 0, marginBottom: '12px', color: '#1e293b', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Cpu size={20} color="#3b82f6" /> AI Generated Response
            </h2>
            <p style={{ lineHeight: '1.6', color: '#334155', whiteSpace: 'pre-wrap', margin: 0 }}>{result.answer}</p>
          </section>

          {/* Reference Material / Document Citations */}
          <section>
            <h2 style={{ fontSize: '1.25rem', marginBottom: '16px', color: '#1e293b', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <BookOpen size={20} color="#64748b" /> Retrieved Context & Citations ({result.sources.length})
            </h2>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
              {result.sources.map((source, index) => (
                <div key={index} style={{ padding: '20px', borderRadius: '8px', border: '1px solid #e2e8f0', backgroundColor: '#ffffff', position: 'relative', overflow: 'hidden' }}>
                  
                  {/* NEW: Visual indicator for the Reranker Score */}
                  <div style={{ position: 'absolute', top: '0', left: '0', width: '4px', height: '100%', backgroundColor: source.relevance_score > 0.5 ? '#10b981' : '#f59e0b' }}></div>
                  
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '12px' }}>
                    <div style={{ fontSize: '0.85rem', fontWeight: 'bold', color: '#3b82f6', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                      📄 {source.document_title}
                    </div>
                    
                    {/* NEW: Displaying the actual reranker score to prove the system's logic */}
                    <div style={{ fontSize: '0.75rem', fontWeight: '600', color: '#64748b', backgroundColor: '#f1f5f9', padding: '4px 8px', borderRadius: '9999px' }}>
                      Relevance: {(source.relevance_score * 100).toFixed(1)}%
                    </div>
                  </div>
                  
                  <div style={{ fontSize: '0.95rem', color: '#475569', lineHeight: '1.6' }}>
                    {source.content}
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}

export default App;