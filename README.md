# IntelliReview
## Multi-Agent Intelligent System for Automated Source Code Review

### 1. Team Members

**University:** Bahria University Islamabad

| No. | Team Member | Roll Number |
|---|----------------|---------------|
| 1 | Ammar Javed    | 01-134242-021 |
| 2 | Muhammad Usama | 01-134242-0296 |
| 3 | Abdul Jamil Hajizada | 01-134242-003 |

---

### 2. What Does This Project Do?

IntelliReview is an intelligent code review system designed to help developers identify potential problems in their source code. It uses four independent AI-based agents to review code for security concerns, bugs, code quality issues, and testing-related problems.

A coordinator combines the results from all four agents and presents the findings in a simple graphical interface. The project supports Python and C/C++ code and uses machine-learning models trained for this project rather than relying on external AI APIs or pretrained inference services.

---

### 3. What to Install

Before running IntelliReview, install the following software.

#### A. Required Software

1. **Python:** Python 3.11 or a compatible version supported by the project's dependencies.
2. **Visual Studio Code:** To open and manage the project.
3. **Python Extension for VS Code:** To run Python files and manage the Python environment.

Download:
- Python: https://www.python.org/downloads/
- Visual Studio Code: https://code.visualstudio.com/

During Python installation on Windows, enable **Add Python to PATH**.

#### B. Python Libraries

The project uses the following libraries:

| Library | Purpose |
|-------|------------------------|
| NumPy | Numerical calculations |
| Pandas | Dataset and data processing |
| Scikit-learn | Machine-learning models |
| Matplotlib | Graphs and visualizations |
| tqdm | Progress bars |
| Joblib | Saving and loading trained models |
| PyYAML | Configuration files |
| Streamlit | Graphical user interface |
| Pytest | Testing |
| Jupyter | Notebook support |
| Ruff | Code checking |
| Radon | Code complexity analysis |
| PyTorch | Neural-network models |

All dependencies are listed in the `requirements.txt` file.

#### C. Install the Libraries

Open the project folder in VS Code.

Open the terminal using:

`Terminal → New Terminal` OR ctrl+shift+`

Create a virtual environment:

```cmd
python -m venv .venv
```

Activate it:

```cmd
.venv\Scripts\activate
```

Upgrade pip:

```cmd
python -m pip install --upgrade pip
```

Install all required libraries:

```cmd
pip install -r requirements.txt
```

If the installation through `requirements.txt` does not work, install the libraries individually:

```cmd
python -m pip install numpy
python -m pip install pandas
python -m pip install scikit-learn==1.9.1
python -m pip install matplotlib
python -m pip install tqdm
python -m pip install joblib
python -m pip install PyYAML
python -m pip install streamlit
python -m pip install pytest
python -m pip install jupyter
python -m pip install ruff
python -m pip install radon
python -m pip install torch
```

**Important:** The Security Agent's saved model requires a compatible Scikit-learn version. Version `1.9.1` was used to resolve the model compatibility issue during project testing.

To check whether the main libraries are installed, run:

```cmd
python -c "import numpy, pandas, sklearn, matplotlib, tqdm, joblib, yaml, streamlit, pytest, torch; print('Libraries installed successfully')"
```

---

### 4. How to Run the Project

Follow these steps in the given order.

#### Step 1: Extract the Project

Extract the downloaded ZIP file to a folder on your computer.

For example:

`C:\Users\YourName\Projects\IntelliReview`

#### Step 2: Open the Project in VS Code

1. Open Visual Studio Code.
2. Select **File → Open Folder**.
3. Select the extracted IntelliReview folder.
4. Open the terminal using **Terminal → New Terminal**.

#### Step 3: Create and Activate the Virtual Environment

Run:

```cmd
python -m venv .venv
```

Then activate it:

```cmd
.venv\Scripts\activate
```

#### Step 4: Install Dependencies

Run:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If any library fails to install, refer to the individual installation commands in Section 3.

#### Step 5: Check the Project Files

Make sure the project contains its required folders and files, including:

- `agents/`
- `coordinator/`
- `config/`
- `models/`
- `data/`
- `interface/`
- `requirements.txt`

The trained model files and required project data must remain in their expected locations. Do not move or rename them.

#### Step 6: Start IntelliReview

The graphical interface is launched through the Streamlit application.

Run this command in the VS Code terminal:

```cmd
python -m streamlit run interface/app.py
```

#### Step 7: Open the Application

After running the command, Streamlit will provide a local address in the terminal.

Open the displayed address in your browser. It is normally:

`http://localhost:8501`

The IntelliReview graphical interface should now appear.

#### Step 8: Perform a Code Review

1. Open the **Code Review** page from the sidebar.
2. Select the programming language.
3. Upload a source-code file or paste code into the editor.
4. Enter the filename if required.
5. Click **Analyze Code**.
6. Wait for the four agents to complete their analysis.
7. Open **Review Results** to examine the findings.

---

### 5. What Should You See?

When the application runs successfully, the IntelliReview home page appears in the browser.

The interface provides the following pages:

**Home Page:** Introduces the project and provides access to the code review functionality.

**Code Review Page:** Allows users to select a programming language, upload a source file, or enter code manually.

**Review Results Page:** Displays the results returned by the review agents, including:

- Total number of findings.
- Severity levels.
- Agent execution status.
- Issue titles and explanations.
- File and line information when available.
- Evidence when available.
- Recommendations for fixing identified issues.
- Suggested tests when provided by an agent.

**About Page:** Provides information about IntelliReview and its functionality.

The four agents work independently:

1. **Security Agent:** Identifies potential security-related concerns.
2. **Bug Detection Agent:** Looks for possible programming errors.
3. **Code Quality Agent:** Checks code structure and complexity.
4. **Testing Agent:** Identifies testing-related weaknesses and suggests tests.

The Coordinator combines the results into one report.

**Note:** The findings depend on the submitted source code and the capabilities of each agent. The system does not guarantee that every issue will be detected. The Security Agent may report potential security concerns without identifying an exact vulnerable line.

#### Expected Result

After a successful review, the application should display the review summary and the findings produced by the agents. Some agents may return no findings if they do not identify an issue in the submitted code.

*Insert an actual screenshot of the running IntelliReview application here before final submission.*

---

### 6. Project Files and Folder Structure

The following is an overview of the main project components.

| File / Folder | Purpose |
|---|---|
| `agents/` | Contains the four independent code review agents. |
| `agents/security_agent.py` | Performs security-related code analysis. |
| `agents/bug_detection_agent.py` | Identifies possible programming bugs. |
| `agents/code_quality_agent.py` | Reviews code quality and complexity. |
| `agents/testing_agent.py` | Checks testing-related aspects of the code. |
| `coordinator/` | Coordinates the agents and combines their findings. |
| `coordinator/coordinator.py` | Main coordination logic for the review process. |
| `config/` | Contains project configuration settings. |
| `config/training_config.py` | Stores machine-learning training configuration. |
| `core/` | Contains core project components. |
| `utils/` | Contains helper functions and utilities. |
| `utils/metrics.py` | Provides evaluation metrics. |
| `data/` | Stores datasets and processed data used by the project. |
| `models/` | Stores the trained machine-learning models and related model files. |
| `interface/` | Contains the graphical user interface. |
| `interface/app.py` | Main Streamlit application used to launch IntelliReview. |
| `training/` | Contains model training-related files and scripts. |
| `evaluation/` | Contains model evaluation-related files and scripts. |
| `requirements.txt` | Lists the Python libraries required by the project. |
| `README.md` | Explains the project, installation, setup, and execution. |
| `tests/` | Contains project tests. |
| `.gitignore` | Specifies files and folders Git should ignore. |

*The ZIP submission should include the actual project files, trained models, required datasets or permitted dataset samples, and all other resources needed to run the application.*

---

### 7. Troubleshooting

**Problem: Python is not recognized**

Check Python installation:

```cmd
python --version
```

If Python is not recognized, install Python and enable the PATH option during installation.

**Problem: Libraries are missing**

Activate the virtual environment and run:

```cmd
pip install -r requirements.txt
```

**Problem: Streamlit command is not recognized**

Run:

```cmd
python -m pip install streamlit
```

Then launch the application again:

```cmd
python -m streamlit run interface/app.py
```

**Problem: Security Agent reports a Scikit-learn compatibility error**

Install the compatible version:

```cmd
python -m pip install scikit-learn==1.9.1
```

**Problem: A trained model or dataset cannot be found**

Check that the `models/` and `data/` folders are present and that their internal folder structure has not been changed.

**Problem: Port 8501 is already in use**

Run Streamlit on another port:

```cmd
python -m streamlit run interface/app.py --server.port 8502
```

Then open:

`http://localhost:8502`

---

### 8. Final Note

IntelliReview is an academic project developed to demonstrate how multiple independent AI-based agents can work together to perform automated source code review. The project combines machine-learning techniques, static code analysis, and a graphical interface to make code review easier to understand and use.

For the best results, keep the original project folder structure and all required datasets and trained model files unchanged.