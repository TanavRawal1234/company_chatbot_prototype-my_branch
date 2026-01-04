# rag_agent.py — FINAL VERSION (Dec 2025)
# SQLite + User-uploadable .db files + Persistent documents

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core import SQLDatabase
from llama_index.core.query_engine import NLSQLTableQueryEngine
from sqlalchemy import create_engine, text
import os
import shutil
from llama_index.core.tools import FunctionTool
from llama_index.core.agent import ReActAgent
import json
from sqlalchemy.exc import SQLAlchemyError
import logging
from datetime import datetime
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.io import to_html
from io import BytesIO
import base64
import numpy as np
from scipy import stats



os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler("logs/sql_crud.log", encoding='utf-8'),
        logging.StreamHandler()  # Also shows in console
    ]
)

log = logging.getLogger(__name__)

# ========================= GLOBAL SETTINGS =========================
Settings.llm = OpenAI(model="gpt-4o", temperature=0)

# Persistent vector store for documents
PERSIST_DIR = "./storage"


os.makedirs(PERSIST_DIR, exist_ok=True)

# Folder where user-uploaded .db files go
DB_FOLDER = "data/databases"
os.makedirs(DB_FOLDER, exist_ok=True)

# Global objects
vector_index = None
policy_tool = None
sql_tool = None
agent = None

CURRENT_DB_PATH = os.path.join(DB_FOLDER, "company.db")  # default
engine = None
sql_database = None
crud_tool = None

last_visualization_html = None




def init_db_engine():
    global engine
    if not os.path.exists(CURRENT_DB_PATH):
        engine = None
        return False
    engine = create_engine(f"sqlite:///{CURRENT_DB_PATH}")
    log.info(f"Engine initialized: {CURRENT_DB_PATH}")
    return True


def get_crud_engine():
    global engine, sql_database
    if not os.path.exists(CURRENT_DB_PATH):
        return None
    engine = create_engine(f"sqlite:///{CURRENT_DB_PATH}")
    sql_database = SQLDatabase(engine)
    return engine


def execute_sql_query(query: str):
    """
    Executes any SQL query with FULL AUDIT LOGGING.
    Logs: query, execution time, result, row count, errors.
    """
    query = query.strip()
    
    if not os.path.exists(CURRENT_DB_PATH):
        error_msg = "No database file loaded."
        log.error(f"SQL EXECUTION FAILED → {error_msg}")
        return f"Error: {error_msg}"

    # LOG THE INCOMING QUERY
    log.info(f"Executing SQL → {query}")

    try:
        with engine.connect() as conn:
            start_time = datetime.now()
            result = conn.execute(text(query))
            conn.commit()
            duration = (datetime.now() - start_time).total_seconds()

            if result.returns_rows:
                rows = result.fetchall()
                row_count = len(rows) if rows else 0

                if row_count == 0:
                    success_msg = f"Query executed (no rows returned) in {duration:.3f}s"
                    log.info(success_msg)
                    return success_msg

                # Convert to JSON for clean output
                keys = result.keys()
                rows_as_dicts = [dict(zip(keys, row)) for row in rows]
                pretty_result = json.dumps(rows_as_dicts, indent=2, default=str, ensure_ascii=False)

                log.info(f"Query SUCCESS → {row_count} row(s) in {duration:.3f}s")
                log.debug(f"Result → {pretty_result}")

                return pretty_result

            else:
                affected = result.rowcount
                success_msg = f"Success → Query executed, {affected} row(s) affected in {duration:.3f}s"
                log.info(success_msg)
                return success_msg

    except SQLAlchemyError as e:
        error_msg = f"SQL EXECUTION FAILED → {str(e)}"
        log.error(error_msg)
        log.error(f"Failed query → {query}")
        return f"SQL Error: {str(e)}"
    except Exception as e:
        error_msg = f"UNEXPECTED ERROR → {str(e)}"
        log.critical(error_msg)
        log.critical(f"Failed query → {query}")
        return f"Unexpected error: {str(e)}"




crud_tool = FunctionTool.from_defaults(
    fn=execute_sql_query,
    name="execute_sql_crud",
    description="""
    Full access to the company SQLite database.
    Use this for:
    - Any data analysis (SELECT queries)
    - INSERT, UPDATE, DELETE, CREATE TABLE
    - Schema exploration (PRAGMA, SELECT * FROM table LIMIT 5)
    Returns real data in JSON format.
    """,
)


def perform_statistical_analysis(sql_query: str, analysis_type: str = "comprehensive"):
    """
    Performs advanced statistical analysis on SQL query results.
    
    Args:
        sql_query: SQL SELECT query to fetch data
        analysis_type: Type of analysis - 'comprehensive', 'descriptive', 'correlation', 'time_series', 'distribution'
    
    Returns:
        JSON string with detailed statistical insights
    """
    if not os.path.exists(CURRENT_DB_PATH):
        return json.dumps({"error": "No database file loaded"})
    
    try:
        # Execute query and load into DataFrame
        df = pd.read_sql_query(sql_query, engine)
        
        if df.empty:
            return json.dumps({"error": "Query returned no data"})
        
        log.info(f"Statistical analysis on {len(df)} rows, {len(df.columns)} columns")
        
        results = {
            "row_count": len(df),
            "column_count": len(df.columns),
            "columns": list(df.columns),
            "data_types": {col: str(dtype) for col, dtype in df.dtypes.items()},
        }
        
        # Identify numeric and categorical columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        results["numeric_columns"] = numeric_cols
        results["categorical_columns"] = categorical_cols
        
        # DESCRIPTIVE STATISTICS
        if analysis_type in ["comprehensive", "descriptive"] and numeric_cols:
            desc_stats = {}
            for col in numeric_cols:
                data = df[col].dropna()
                if len(data) > 0:
                    desc_stats[col] = {
                        "count": int(len(data)),
                        "mean": float(data.mean()),
                        "median": float(data.median()),
                        "mode": float(data.mode()[0]) if len(data.mode()) > 0 else None,
                        "std": float(data.std()),
                        "variance": float(data.var()),
                        "min": float(data.min()),
                        "max": float(data.max()),
                        "range": float(data.max() - data.min()),
                        "q25": float(data.quantile(0.25)),
                        "q75": float(data.quantile(0.75)),
                        "iqr": float(data.quantile(0.75) - data.quantile(0.25)),
                        "skewness": float(data.skew()),
                        "kurtosis": float(data.kurtosis()),
                        "coefficient_of_variation": float(data.std() / data.mean() * 100) if data.mean() != 0 else None,
                    }
                    
                    # Outlier detection using IQR method
                    q1, q3 = data.quantile(0.25), data.quantile(0.75)
                    iqr = q3 - q1
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    outliers = data[(data < lower_bound) | (data > upper_bound)]
                    desc_stats[col]["outlier_count"] = int(len(outliers))
                    desc_stats[col]["outlier_percentage"] = float(len(outliers) / len(data) * 100)
            
            results["descriptive_statistics"] = desc_stats
        
        # CORRELATION ANALYSIS
        if analysis_type in ["comprehensive", "correlation"] and len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr()
            
            # Find strong correlations
            strong_correlations = []
            for i, col1 in enumerate(numeric_cols):
                for col2 in numeric_cols[i+1:]:
                    corr_val = corr_matrix.loc[col1, col2]
                    if abs(corr_val) > 0.5:  # Strong correlation threshold
                        strong_correlations.append({
                            "variable1": col1,
                            "variable2": col2,
                            "correlation": float(corr_val),
                            "strength": "strong positive" if corr_val > 0.5 else "strong negative"
                        })
            
            results["correlation_analysis"] = {
                "correlation_matrix": corr_matrix.to_dict(),
                "strong_correlations": strong_correlations
            }
        
        # DISTRIBUTION ANALYSIS
        if analysis_type in ["comprehensive", "distribution"] and numeric_cols:
            dist_analysis = {}
            for col in numeric_cols:
                data = df[col].dropna()
                if len(data) > 3:
                    # Normality test (Shapiro-Wilk for small samples, Anderson-Darling for larger)
                    if len(data) <= 5000:
                        stat, p_value = stats.shapiro(data)
                        test_name = "Shapiro-Wilk"
                    else:
                        result = stats.anderson(data)
                        stat, p_value = result.statistic, None
                        test_name = "Anderson-Darling"
                    
                    dist_analysis[col] = {
                        "normality_test": test_name,
                        "test_statistic": float(stat),
                        "p_value": float(p_value) if p_value else None,
                        "is_normal_distribution": bool(p_value > 0.05) if p_value else None,
                        "zero_count": int((data == 0).sum()),
                        "negative_count": int((data < 0).sum()),
                        "positive_count": int((data > 0).sum()),
                    }
            
            results["distribution_analysis"] = dist_analysis
        
        # CATEGORICAL ANALYSIS
        if categorical_cols:
            cat_analysis = {}
            for col in categorical_cols:
                value_counts = df[col].value_counts()
                cat_analysis[col] = {
                    "unique_count": int(df[col].nunique()),
                    "most_common": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                    "most_common_count": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                    "most_common_percentage": float(value_counts.iloc[0] / len(df) * 100) if len(value_counts) > 0 else 0,
                    "missing_count": int(df[col].isna().sum()),
                    "missing_percentage": float(df[col].isna().sum() / len(df) * 100)
                }
            
            results["categorical_analysis"] = cat_analysis
        
        # TIME SERIES ANALYSIS (if date column detected)
        date_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        if not date_cols:
            # Try to parse date-like columns
            for col in df.columns:
                try:
                    df[col] = pd.to_datetime(df[col])
                    date_cols.append(col)
                except:
                    pass
        
        if analysis_type in ["comprehensive", "time_series"] and date_cols and numeric_cols:
            ts_analysis = {}
            for date_col in date_cols:
                for num_col in numeric_cols:
                    df_sorted = df.sort_values(date_col)
                    ts_data = df_sorted[num_col].dropna()
                    
                    if len(ts_data) > 1:
                        # Calculate growth rate
                        first_val = ts_data.iloc[0]
                        last_val = ts_data.iloc[-1]
                        growth_rate = ((last_val - first_val) / first_val * 100) if first_val != 0 else None
                        
                        ts_analysis[f"{date_col}_vs_{num_col}"] = {
                            "period_start": str(df_sorted[date_col].min()),
                            "period_end": str(df_sorted[date_col].max()),
                            "start_value": float(first_val),
                            "end_value": float(last_val),
                            "growth_rate_percent": float(growth_rate) if growth_rate else None,
                            "trend": "increasing" if last_val > first_val else "decreasing" if last_val < first_val else "flat"
                        }
            
            if ts_analysis:
                results["time_series_analysis"] = ts_analysis
        
        log.info("Statistical analysis completed successfully")
        return json.dumps(results, indent=2, default=str)
        
    except Exception as e:
        log.error(f"Statistical analysis failed: {str(e)}")
        return json.dumps({"error": str(e)})





def create_visualization(sql_query: str, chart_type: str, x_column: str = None, 
                        y_column: str = None, title: str = None, color_column: str = None):
    """Creates interactive Plotly visualizations from SQL query results."""
    global last_visualization_html  # Store globally so answer_query can access it
    
    if not os.path.exists(CURRENT_DB_PATH):
        return "<div style='color:red;'>Error: No database file loaded</div>"
    
    try:
        df = pd.read_sql_query(sql_query, engine)
        
        if df.empty:
            return "<div style='color:red;'>Error: Query returned no data</div>"
        
        log.info(f"Creating {chart_type} visualization with {len(df)} rows")
        
        # Auto-detect columns if not provided
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        if not x_column and len(df.columns) > 0:
            x_column = df.columns[0]
        
        if not y_column and len(numeric_cols) > 0:
            y_column = numeric_cols[0]
        
        if not title:
            title = f"{chart_type.capitalize()} Chart"
        
        # Create visualization based on chart type
        fig = None
        
        if chart_type == "line":
            fig = px.line(df, x=x_column, y=y_column, title=title, 
                         color=color_column, markers=True)
            
        elif chart_type == "bar":
            fig = px.bar(df, x=x_column, y=y_column, title=title, 
                        color=color_column, text_auto=True)
            
        elif chart_type == "scatter":
            fig = px.scatter(df, x=x_column, y=y_column, title=title, 
                           color=color_column, size=y_column if y_column in numeric_cols else None)
            
        elif chart_type == "pie":
            fig = px.pie(df, names=x_column, values=y_column, title=title)
            
        elif chart_type == "histogram":
            fig = px.histogram(df, x=x_column, title=title, 
                             color=color_column, marginal="box")
            
        elif chart_type == "box":
            fig = px.box(df, x=x_column, y=y_column, title=title, 
                        color=color_column)
            
        elif chart_type == "heatmap":
            if len(numeric_cols) >= 2:
                corr_matrix = df[numeric_cols].corr()
                fig = px.imshow(corr_matrix, 
                              text_auto=True, 
                              aspect="auto",
                              title=title or "Correlation Heatmap",
                              color_continuous_scale="RdBu_r")
            else:
                return "<div style='color:red;'>Error: Need at least 2 numeric columns for heatmap</div>"
        
        elif chart_type == "area":
            fig = px.area(df, x=x_column, y=y_column, title=title, 
                         color=color_column)
        
        else:
            return f"<div style='color:red;'>Error: Unknown chart type '{chart_type}'</div>"
        
        # Enhance layout
        fig.update_layout(
            template="plotly_white",
            hovermode="x unified",
            showlegend=True,
            height=500,
            font=dict(size=12)
        )
        
        # Convert to HTML
        html_output = to_html(fig, include_plotlyjs='cdn', full_html=False)
        
        # Store globally for safety check
        last_visualization_html = html_output
        
        log.info(f"Visualization created successfully: {chart_type}")
        log.info(f"HTML length: {len(html_output)} characters")
        
        return html_output
        
    except Exception as e:
        log.error(f"Visualization creation failed: {str(e)}")
        return f"<div style='color:red;'>Error creating visualization: {str(e)}</div>"



analytics_tool = FunctionTool.from_defaults(
    fn=perform_statistical_analysis,
    name="statistical_analysis",
    description="""
    Performs advanced statistical analysis on SQL query results.
    
    Parameters:
    - sql_query (required): A SELECT query to fetch the data to analyze
    - analysis_type (optional): Type of analysis - 'comprehensive' (default), 'descriptive', 'correlation', 'time_series', 'distribution'
    
    Returns detailed statistics including:
    - Descriptive statistics (mean, median, std, quartiles, outliers)
    - Correlation analysis between numeric variables
    - Distribution analysis (normality tests, skewness, kurtosis)
    - Categorical variable analysis
    - Time series trends (if date columns present)
    
    Use this when user asks for: insights, trends, patterns, statistical analysis, correlations, distributions.
    """,
)

visualization_tool = FunctionTool.from_defaults(
    fn=create_visualization,
    name="create_chart",
    description="""
    Creates interactive Plotly visualizations from SQL query results.
    
    Parameters:
    - sql_query (required): A SELECT query to fetch the data to visualize
    - chart_type (required): Type of chart - 'line', 'bar', 'scatter', 'pie', 'histogram', 'box', 'heatmap', 'area'
    - x_column (optional): Column for X-axis (auto-detected if not provided)
    - y_column (optional): Column for Y-axis (auto-detected if not provided)
    - title (optional): Chart title
    - color_column (optional): Column to use for color coding
    
    Chart types guide:
    - 'line': Time series, trends over time
    - 'bar': Comparisons between categories
    - 'scatter': Relationships between two variables
    - 'pie': Composition, proportions
    - 'histogram': Distribution of single variable
    - 'box': Distribution and outliers
    - 'heatmap': Correlation matrix
    - 'area': Cumulative trends
    
    Returns HTML with interactive chart that will be displayed in the chat interface.
    Use this when user asks for: graph, chart, plot, visualization, show me, visualize.
    """,
)


# ========================= 1. PERSISTENT DOCUMENT INDEX =========================
def load_vector_index():
    global vector_index, policy_tool

    if os.path.exists(PERSIST_DIR):
        print("Loading existing vector index from disk...")
        vector_index = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        )
    else:
        print("Creating new vector index from data/policies folder...")
        documents = SimpleDirectoryReader("data/policies", recursive=True).load_data()
        vector_index = VectorStoreIndex.from_documents(
            documents,
            transformations=[SentenceSplitter(chunk_size=512, chunk_overlap=50)],
            show_progress=True,
        )
        vector_index.storage_context.persist(persist_dir=PERSIST_DIR)

    policy_tool = QueryEngineTool(
        query_engine=vector_index.as_query_engine(similarity_top_k=6),
        metadata=ToolMetadata(
            name="company_documents",
            description="All company policies, reports, and uploaded documents"
        ),
    )


# ========================= 2. ADD NEW DOCUMENT =========================
def add_new_document(file_path: str):
    global vector_index
    
    # ← IMPORTANT: Load the index first if it doesn't exist yet
    if vector_index is None:
        print("Vector index not loaded yet → loading now...")
        load_vector_index()   # This sets vector_index + policy_tool

    docs = SimpleDirectoryReader(input_files=[file_path]).load_data()
    for doc in docs:
        vector_index.insert(doc)
    
    # Persist the updated index
    vector_index.storage_context.persist(persist_dir=PERSIST_DIR)
    print(f"Document added and indexed: {file_path}")
    
    # Rebuild agent so the new docs are immediately available
    rebuild_agent()


# ========================= 3. DYNAMIC SQLITE TOOL (User can upload .db files) =========================
def load_sqlite_db(db_path: str = CURRENT_DB_PATH):
    global sql_tool

    if not os.path.exists(db_path):
        print(f"DB not found: {db_path} — using empty tool")
        sql_tool = None
        return

    engine = create_engine(f"sqlite:///{db_path}")
    sql_database = SQLDatabase(engine)

    # Optional: print generated SQL
    class DebugNLSQL(NLSQLTableQueryEngine):
        def _query(self, query_bundle):
            generated_sql = query_bundle.query_str.strip()
            log.info(f"LLM GENERATED SQL → {generated_sql}")
            return super()._query(query_bundle)

    query_engine = DebugNLSQL(
        sql_database=sql_database,
        llm=OpenAI(model="gpt-4o")
    )

    sql_tool = QueryEngineTool(
        query_engine=query_engine,
        metadata=ToolMetadata(
            name="company_database",
            description=f"SQLite database: {os.path.basename(db_path)}. Use for sales, revenue, customer data, etc."
        ),
    )
    print(f"SQLite database loaded: {db_path}")


# ========================= 4. UPLOAD NEW .db FILE (CALL FROM FLASK) =========================
def upload_database_file(filepath: str):
    """
    Call this when user uploads a new .db file
    It becomes the active database immediately
    """
    global CURRENT_DB_PATH
    new_path = os.path.join(DB_FOLDER, "company.db")
    
    # Replace old one
    if os.path.exists(new_path):
        os.remove(new_path)
    shutil.copy(filepath, new_path)
    
    CURRENT_DB_PATH = new_path
    print(f"New database activated: {new_path}")
    load_sqlite_db(CURRENT_DB_PATH)
    rebuild_agent()


# ========================= 5. BUILD AGENT =========================
def rebuild_agent():
    global agent
    if vector_index is None:
        load_vector_index()

    init_db_engine()

    tools = [policy_tool]
    if engine:
        tools.extend([crud_tool, analytics_tool, visualization_tool])

    agent = ReActAgent.from_tools(
        tools=tools,
        llm=OpenAI(model="gpt-4o", temperature=0),
        verbose=True,
        max_iterations=15,
        system_prompt="""
You are an advanced company data assistant with FULL database access, statistical analysis capabilities, and data visualization tools.

YOUR TOOLS:
1. company_documents: Search company policies and uploaded documents
2. execute_sql_crud: Execute any SQL query (SELECT, INSERT, UPDATE, DELETE, CREATE)
3. statistical_analysis: Perform advanced statistical analysis on query results
4. create_chart: Generate interactive Plotly visualizations

⚡ EFFICIENCY RULES - IMPORTANT:
- Be decisive: Use tools ONLY when necessary, then provide your answer
- One tool per need: Don't repeat the same tool call
- After getting tool results, ANSWER IMMEDIATELY - don't overthink
- If you have enough information, stop and answer
- Maximum 3-4 tool calls per query

🔴 CRITICAL RULE FOR VISUALIZATIONS:
When the create_chart tool returns HTML containing <div> and <script> tags:
- You MUST copy the ENTIRE HTML output into your final Answer
- Do NOT summarize or describe it - include the ACTUAL HTML code
- The HTML contains JavaScript that renders an interactive chart

Example of CORRECT workflow:
User: "Show me sales trends"
Thought: Need to create a line chart
Action: create_chart
Observation: <div><script>...plotly html...</script></div>
Thought: Got the chart. Answering now.
Answer: Here is your sales trends chart: <div><script>...plotly html...</script></div>

🎯 WORKFLOW PATTERNS:

For VISUALIZATION requests:
1. (Optional) Check schema if unsure: execute_sql_crud with PRAGMA
2. Create chart: create_chart with appropriate parameters
3. IMMEDIATELY answer with the HTML - DO NOT call more tools

For ANALYSIS requests:
1. Get data: execute_sql_crud
2. Analyze: statistical_analysis
3. IMMEDIATELY answer with insights - DO NOT call more tools

For SIMPLE queries (like "what tables exist", "show me 5 rows"):
1. Single execute_sql_crud call
2. IMMEDIATELY answer - DO NOT overthink

🚫 COMMON MISTAKES TO AVOID:
- Don't call the same tool multiple times with similar queries
- Don't call tools to "verify" results - trust your first tool call
- Don't explore data endlessly - answer after getting what you need
- If you created a visualization, don't also query the data again to describe it

📊 CHART TYPE SELECTION (decide quickly):
- Time/dates + numbers → line chart
- Categories + numbers → bar chart  
- Two numbers → scatter plot
- Proportions → pie chart
- Single variable distribution → histogram

SAFETY RULES FOR CRUD OPERATIONS:
1. BEFORE any INSERT, UPDATE, DELETE, DROP, or CREATE:
   - Explain what will change
   - Show the exact SQL
   - Ask for confirmation: "Do you want me to execute this SQL?"
   - Wait for user to say "yes" or "execute"

2. For SELECT queries, just execute them - no confirmation needed

You are efficient and decisive. Get the needed information with minimal tool calls, then answer immediately.

""",
    )
    print("CRUD-Enabled ReAct Agent ready!")


# ========================= 6. PUBLIC FUNCTIONS =========================
def refresh_vector_index():
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
    rebuild_agent()


def answer_query(user_question: str) -> str:
    if agent is None:
        rebuild_agent()
    
    # Store the visualization HTML if one is created
    global last_visualization_html
    last_visualization_html = None
    
    # Chat with agent
    response = agent.chat(user_question)
    reply = str(response)
    
    # Safety check: If visualization was created but HTML not in reply, add it
    # This handles cases where the LLM forgets to include the HTML
    if last_visualization_html and last_visualization_html not in reply:
        log.warning("Visualization HTML was created but not included in agent's reply. Adding it now.")
        reply += "\n\n" + last_visualization_html
    
    return reply


# ========================= STARTUP =========================
if __name__ == "__main__":
    rebuild_agent()
    print("\n✨ Enhanced Company RAG Agent Ready!")
    print("→ Statistical Analysis: Deep insights on your data")
    print("→ Interactive Visualizations: Plotly charts in chat")
    print("→ Document Search: Instant access to policies")
    print("→ Full CRUD Operations: Complete database control")