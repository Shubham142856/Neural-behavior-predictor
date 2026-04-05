import os
import time
import logging
import random
import pandas as pd
from sklearn.cluster import KMeans
from dotenv import load_dotenv

# Load environment variables from config.env
CONFIG_PATH = os.path.join(os.path.dirname(__file__), '..', 'config.env')
load_dotenv(CONFIG_PATH)

logger = logging.getLogger(__name__)

# Try to import Gemini API (optional, only for advanced features)
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

class ClusterAnalyzer:
    """
    Performs K-Means clustering on user embeddings and manages cluster-related operations.
    """

    def __init__(self, n_clusters, max_retries=3):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.max_retries = max_retries

        # Load the Gemini API key from the environment (optional)
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.client = None
        
        if self.api_key and HAS_GEMINI:
            try:
                genai.configure(api_key=self.api_key)
                self.client = genai.GenerativeModel('gemini-pro')
                logger.info("✓ Gemini API configured for cluster descriptions")
            except Exception as e:
                logger.warning(f"Failed to configure Gemini API: {e}. Clustering will work without descriptions.")
        elif self.api_key and not HAS_GEMINI:
            logger.warning("GEMINI_API_KEY set but google-generativeai not installed. Install with: pip install google-generativeai")
        else:
            logger.info("GEMINI_API_KEY not set. Basic clustering works fine, but AI-powered descriptions unavailable.")

    def fit_and_predict(self, embeddings_file="user_combined_embeddings.csv", output_file="clustered_users.csv"):
        df = pd.read_csv(embeddings_file, header=None, index_col=0)
        user_ids = df.index.tolist()
        X = df.values

        labels = self.kmeans.fit_predict(X)

        result_df = pd.DataFrame({"user_id": user_ids, "cluster": labels})
        result_df.to_csv(output_file, index=False)

        logger.info(f"Cluster assignments saved to: {output_file}")
        return result_df

    def generate_cluster_samples(self, clustered_data_file, raw_data_file, sample_output_file, n_samples=5):
        relevant_columns = [
            "event_date", "event_timestamp", "user_pseudo_id", "page_location",
            "page_title", "page_referrer", "engagement_time_msec", "device_browser", "geo_country"
        ]

        clustered_df = pd.read_csv(clustered_data_file)
        raw_df = pd.read_csv(raw_data_file)
        raw_df = raw_df[raw_df["event_name"] == "page_view"]
        raw_df = raw_df[relevant_columns]

        samples = []
        for c in range(self.n_clusters):
            cluster_members = clustered_df[clustered_df['cluster'] == c]['user_id'].tolist()
            if not cluster_members:
                logger.info(f"No members in cluster {c}. Skipping sampling.")
                continue

            sample_size = min(n_samples, len(cluster_members))
            sampled_users = random.sample(cluster_members, sample_size)
            subset_raw = raw_df[raw_df['user_pseudo_id'].isin(sampled_users)]

            if subset_raw.empty:
                logger.warning(f"No matching user records found for cluster {c}.")
                continue

            subset_raw["cluster"] = c
            samples.append(subset_raw)

        if samples:
            sampled_df = pd.concat(samples, ignore_index=True)
            sampled_df.to_csv(sample_output_file, index=False)
            logger.info(f"Cluster samples saved to: {sample_output_file}")
        else:
            logger.warning("No samples generated. Check cluster and raw data.")

    def perform_quantitative_analysis(self, clustered_data_file, raw_data_file, output_file):
        clustered_df = pd.read_csv(clustered_data_file)
        raw_df = pd.read_csv(raw_data_file)
        raw_df = raw_df[raw_df["event_name"] == "page_view"]

        quantitative_results = []
        for c in range(self.n_clusters):
            cluster_members = clustered_df[clustered_df['cluster'] == c]['user_id'].tolist()
            cluster_data = raw_df[raw_df['user_pseudo_id'].isin(cluster_members)]

            avg_page_views = cluster_data.groupby('user_pseudo_id').size().mean()
            top_urls = cluster_data['page_location'].value_counts().head(3).to_dict()
            top_browsers = cluster_data['device_browser'].value_counts().head(3).to_dict()
            avg_engagement = cluster_data['engagement_time_msec'].mean()

            quantitative_results.append({
                "cluster": c,
                "avg_page_views": avg_page_views,
                "top_urls": top_urls,
                "top_browsers": top_browsers,
                "avg_engagement_time": avg_engagement
            })

        pd.DataFrame(quantitative_results).to_csv(output_file, index=False)
        logger.info(f"Quantitative analysis saved to: {output_file}")
        return quantitative_results

    def describe_clusters(self, sampled_data_file, gpt_output_file):
        sampled_df = pd.read_csv(sampled_data_file)

        descriptions = {}
        with open(gpt_output_file, "w", encoding="utf-8") as f:
            for c in range(self.n_clusters):
                cluster_data = sampled_df[sampled_df['cluster'] == c]
                if cluster_data.empty:
                    description = f"Cluster {c} is empty or has no sampled data."
                else:
                    subset_text = self._convert_records_to_text(cluster_data)
                    prompt = (
                        f"Describe the typical behavior of users in cluster {c}.\n"
                        f"Here is a sample of user records:\n\n"
                        f"{subset_text}\n\n"
                        f"Provide a concise and detailed summary."
                    )
                    description = self._call_gpt4(prompt)

                descriptions[c] = description
                f.write(f"Cluster {c}:\n{description}\n\n")

        logger.info(f"Cluster descriptions saved to: {gpt_output_file}")
        return descriptions

    def generate_overall_analysis(self, quantitative_file, description_file, output_file):
        """
        Combines the cluster quantitative analysis and gemini descriptions
        into a single comparative summary and saves it to a text file.
        """
        quantitative_df = pd.read_csv(quantitative_file)

        with open(description_file, "r", encoding="utf-8") as desc_file:
            descriptions = desc_file.read()

        prompt = (
            f"Based on the following quantitative analysis:\n\n"
            f"{quantitative_df.to_string(index=False)}\n\n"
            f"And these cluster descriptions:\n\n"
            f"{descriptions}\n\n"
            f"Provide a comparative summary highlighting key differences, similarities, and insights across clusters."
        )

        overall_analysis = self._call_gpt4(prompt)

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(overall_analysis)

        logger.info(f"Overall comparative analysis saved to: {output_file}")

    def perform_interactive_qna(self, sample_file, quantitative_file, overall_file):
        """
        Interactive Q&A session using Gemini API, incorporating sample data and analysis.
        """
        if not self.client:
            logger.warning("Gemini API is not configured. Q&A session cannot proceed.")
            print("Q&A feature requires GEMINI_API_KEY to be set. See README for setup instructions.")
            return

        sample_data = pd.read_csv(sample_file)
        quantitative_data = pd.read_csv(quantitative_file)
        with open(overall_file, "r", encoding="utf-8") as f:
            overall_summary = f.read()

        print("\nInteractive Q&A Session. Type 'exit' to end the session.")
        while True:
            user_question = input("Ask a question about the clusters: ")
            if user_question.lower() == "exit":
                print("Exiting Q&A session.")
                break

            prompt = (
                f"Using the following data:\n\n"
                f"Sample Data:\n{sample_data.to_string(index=False)}\n\n"
                f"Quantitative Analysis:\n{quantitative_data.to_string(index=False)}\n\n"
                f"Overall Summary:\n{overall_summary}\n\n"
                f"Answer the user's question:\n{user_question}"
            )

            try:
                response = self.client.generate_content(prompt)
                print(f"Answer: {response.text}\n")
            except Exception as e:
                logger.error(f"Error during Q&A: {e}")
                print("Could not process your question. Please try again.")

    def _convert_records_to_text(self, dataframe):
        records = dataframe.to_dict(orient='records')
        formatted_records = [", ".join(f"{key}: {value}" for key, value in record.items()) for record in records]
        return "\n".join(formatted_records)

    def _call_gpt4(self, prompt):
        """Call Gemini API to generate description. Returns fallback if API unavailable."""
        if not self.client:
            logger.warning("Gemini API not configured. Returning basic summary instead.")
            return "API not configured. Unable to generate detailed description. Please set GEMINI_API_KEY to enable this feature."
        
        for attempt in range(self.max_retries):
            try:
                response = self.client.generate_content(
                    f"You are a behavioral analysis expert. {prompt}",
                    generation_config=genai.types.GenerationConfig(
                        max_output_tokens=500,
                        temperature=0.7,
                    )
                )
                return response.text
            except Exception as e:
                logger.warning(f"Gemini API error (attempt {attempt + 1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2)

        return "Failed to generate description after multiple retries. Please check your API key."
