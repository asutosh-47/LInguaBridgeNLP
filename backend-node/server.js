const express = require('express');
const cors = require('cors');
const axios = require('axios');

const app = express();
const PORT = 5000;

// Middleware
app.use(cors());
app.use(express.json());

// 1. Route to get available languages from Python
app.get('/api/languages', async (req, res) => {
    try {
        const pythonResponse = await axios.get('http://localhost:8000/api/languages');
        res.json(pythonResponse.data);
    } catch (error) {
        console.error("Error connecting to Python Engine:", error.message);
        res.status(500).json({ error: "NLP Engine is currently down." });
    }
});

// 2. Route to process translations
app.post('/api/translate', async (req, res) => {
    const { text, target_lang } = req.body;

    try {
        // Here is where Node.js acts as a gateway and forwards the data to Python
        const pythonResponse = await axios.post('http://localhost:8000/api/translate', {
            text: text,
            target_lang: target_lang
        });
        
        // You could add MongoDB code here to save the result before sending it to the user!
        
        // Send the Python results back to the React Frontend
        res.json(pythonResponse.data);
    } catch (error) {
        console.error("Error connecting to Python Engine:", error.message);
        res.status(500).json({ error: "Failed to process translation." });
    }
});

app.listen(PORT, () => {
    console.log(`🚀 Node.js Gateway running on http://localhost:${PORT}`);
});