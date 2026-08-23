import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.HashMap;
import java.util.Map;
import org.json.JSONArray;
import org.json.JSONObject;

/**
 * The LLMEvaluator class is a Singleton responsible for interfacing with a local
 * is support only LM studio i have never tested it with different provider
 * to evaluate the semantic accuracy of translations.
 */
public class LLMEvaluator {

    private static LLMEvaluator instance;
    
    private static final String MODEL_NAME = "insert model name"; 
    private static final String LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"; 
    private static final String PROMPT_PATH = "prompt.txt";
    
    private final HttpClient httpClient;
    private String promptTemplate;

    /**
     * Retrieves the Singleton instance of the LLMEvaluator.
     * @return the unique instance of the evaluator
     */
    public static LLMEvaluator getInstance() {
        if (instance == null) {
            instance = new LLMEvaluator();
        }
        return instance;
    }

    /**
     * Private constructor to enforce Singleton pattern.
     * Initializes the HTTP client and loads the system prompt.
     */
    private LLMEvaluator() {
        this.httpClient = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .build();
        this.create();
    }
    
    /**
     * Reads the evaluation prompt template from the file system.
     */
    private void create() {
        try {
            this.promptTemplate = Files.readString(Path.of(PROMPT_PATH));
            System.out.println("[LLMEvaluator] Evaluator prompt uploaded.");
        } catch (Exception e) {
            System.err.println("[LLMEvaluator] ERROR : impossible to read " + PROMPT_PATH);
        }
    }

    /**
     * Evaluates a batch of test cases by prompting the LLM.
     * @param batchInput a JSON array containing the pairs of expected and actual responses
     * @return a Map linking each test case ID to its corresponding semantic score
     */
    public Map<Integer, Double> generateBatch(JSONArray batchInput) {
        Map<Integer, Double> scores = new HashMap<>();
        
        if (batchInput == null || batchInput.isEmpty()) {
            return scores;
        }

        String finalPrompt = this.promptTemplate + "\n\nINPUT DATA:\n" + batchInput.toString(2);

        JSONObject payload = new JSONObject();
        payload.put("model", MODEL_NAME);
        payload.put("stream", false);
        payload.put("temperature", 0.0);
        
        JSONArray messages = new JSONArray();
        JSONObject userMessage = new JSONObject();
        userMessage.put("role", "user");
        userMessage.put("content", finalPrompt);
        messages.put(userMessage);

        payload.put("messages", messages);

        try {
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(LM_STUDIO_URL))
                    .timeout(Duration.ofMinutes(5)) 
                    .header("Content-Type", "application/json")
                    .POST(HttpRequest.BodyPublishers.ofString(payload.toString()))
                    .build();

            HttpResponse<String> response = httpClient.send(request, HttpResponse.BodyHandlers.ofString());

            if (response.statusCode() != 200) {
                System.err.println("[LLMEvaluator] HTTP Error: " + response.statusCode());
                return scores;
            }

            JSONObject jsonResponse = new JSONObject(response.body());
            
            String responseText = jsonResponse.getJSONArray("choices")
                                              .getJSONObject(0)
                                              .getJSONObject("message")
                                              .getString("content")
                                              .trim();

            if (responseText.startsWith("```json")) {
                responseText = responseText.replaceFirst("```json\n?", "");
                if (responseText.endsWith("```")) {
                    responseText = responseText.substring(0, responseText.length() - 3);
                }
            }

            System.out.println("[LLMEvaluator] Batch evaluation received!");

            JSONObject llmOutput = new JSONObject(responseText);
            JSONArray resultsArray = llmOutput.getJSONArray("results");

            for (int i = 0; i < resultsArray.length(); i++) {
                JSONObject res = resultsArray.getJSONObject(i);
                int id = res.getInt("id");
                double score = res.getDouble("score");
                scores.put(id, score);
            }

        } catch (Exception e) {
            System.err.println("[LLMEvaluator] Network/Parsing error: " + e.getMessage());
        }
        
        return scores;
    }
}