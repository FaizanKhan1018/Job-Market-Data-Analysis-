"""
Job Market Analysis - Complete Data Science Project
==================================================
Author: Data Science Portfolio
Description: Industry-ready analysis of job postings with advanced features,
            comprehensive EDA, and professional visualizations.

This project demonstrates:
- Professional data cleaning and preprocessing
- Feature engineering and extraction
- Comprehensive exploratory data analysis
- Statistical insights and business recommendations
- Production-quality code with proper documentation
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
import os
import logging
from collections import Counter
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Union
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set plotting style for professional appearance
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

class JobMarketAnalyzer:
    """
    A comprehensive job market analyzer for data science and tech roles.
    
    This class provides end-to-end analysis capabilities including:
    - Data loading from CSV and JSON formats
    - Professional data cleaning and preprocessing
    - Advanced feature engineering
    - Comprehensive exploratory data analysis
    - Statistical insights and business intelligence
    - Professional visualization and reporting
    
    Attributes:
        df (pd.DataFrame): Main dataset after processing
        raw_data (pd.DataFrame): Original unprocessed data
        skills_keywords (List[str]): Comprehensive list of technical skills
        insights (Dict): Collection of analytical insights
    """
    
    def __init__(self):
        """Initialize the JobMarketAnalyzer with default configurations."""
        self.df = None
        self.raw_data = None
        self.insights = {}
        
        # Comprehensive skills taxonomy for tech roles
        self.skills_keywords = {
            'programming': ['python', 'r', 'sql', 'java', 'scala', 'javascript', 'c++', 'c#', 'go', 'rust'],
            'data_viz': ['tableau', 'power bi', 'powerbi', 'looker', 'qlik', 'd3.js', 'matplotlib', 'seaborn'],
            'ml_frameworks': ['tensorflow', 'pytorch', 'keras', 'scikit-learn', 'sklearn', 'xgboost', 'lightgbm'],
            'cloud': ['aws', 'azure', 'gcp', 'google cloud', 'docker', 'kubernetes', 'terraform'],
            'big_data': ['spark', 'hadoop', 'hive', 'pig', 'kafka', 'airflow', 'databricks', 'snowflake'],
            'devops': ['git', 'github', 'gitlab', 'jenkins', 'ci/cd', 'docker', 'kubernetes'],
            'ai_ml': ['machine learning', 'deep learning', 'nlp', 'computer vision', 'neural networks'],
            'analytics': ['statistics', 'excel', 'jupyter', 'pandas', 'numpy', 'scipy'],
            'databases': ['mongodb', 'postgresql', 'mysql', 'oracle', 'redis', 'cassandra', 'elasticsearch'],
            'systems': ['linux', 'unix', 'bash', 'shell', 'api', 'microservices']
        }
        
        # Flatten skills list for processing
        self.all_skills = []
        for category, skills in self.skills_keywords.items():
            self.all_skills.extend(skills)
        
        logger.info("JobMarketAnalyzer initialized successfully")
    
    def load_data(self, csv_path: str = "datasetti/jobs_dataset.csv", 
                  json_path: str = "datasetti/jobs_dataset.json") -> bool:
        """
        Load job data from both CSV and JSON sources with error handling.
        
        Args:
            csv_path (str): Path to CSV file
            json_path (str): Path to JSON file
            
        Returns:
            bool: True if data loaded successfully, False otherwise
        """
        logger.info("Starting data loading process...")
        
        try:
            # Attempt to load CSV data
            if os.path.exists(csv_path):
                self.df = pd.read_csv(csv_path, encoding='utf-8', low_memory=False)
                logger.info(f"CSV data loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
                
            # Attempt to load and merge JSON data if available
            if os.path.exists(json_path):
                with open(json_path, 'r', encoding='utf-8') as f:
                    json_data = json.load(f)
                
                # Convert JSON to DataFrame
                json_df = pd.json_normalize(json_data)
                logger.info(f"JSON data loaded: {json_df.shape[0]} rows, {json_df.shape[1]} columns")
                
                # If CSV wasn't loaded, use JSON data
                if self.df is None:
                    self.df = json_df
                # Otherwise, merge or compare datasets
                else:
                    # Simple merge if they have similar structure
                    if len(json_df) > len(self.df):
                        self.df = json_df
                        logger.info("Using JSON data as it contains more records")
            
            if self.df is None:
                logger.error("No data could be loaded from provided paths")
                return False
            
            # Store raw data copy for reference
            self.raw_data = self.df.copy()
            
            # Basic data validation
            if len(self.df) == 0:
                logger.error("Dataset is empty")
                return False
            
            logger.info(f"Data loading completed successfully. Final dataset: {self.df.shape}")
            self._log_data_overview()
            return True
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            return False
    
    def _log_data_overview(self):
        """Log basic overview of loaded data."""
        logger.info("=== DATA OVERVIEW ===")
        logger.info(f"Total records: {len(self.df):,}")
        logger.info(f"Total columns: {len(self.df.columns)}")
        logger.info(f"Memory usage: {self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Log column information
        logger.info("Available columns:")
        for i, col in enumerate(self.df.columns):
            logger.info(f"  {i+1}. {col} ({self.df[col].dtype})")
    
    def clean_data(self) -> Dict[str, any]:
        """
        Comprehensive data cleaning pipeline with detailed logging.
        
        Returns:
            Dict: Summary of cleaning operations performed
        """
        logger.info("=== STARTING DATA CLEANING PIPELINE ===")
        cleaning_summary = {
            'original_shape': self.df.shape,
            'operations': []
        }
        
        # 1. Standardize column names for consistency
        self._standardize_column_names(cleaning_summary)
        
        # 2. Handle missing values strategically
        self._handle_missing_values(cleaning_summary)
        
        # 3. Parse and standardize salary information
        self._parse_salary_data(cleaning_summary)
        
        # 4. Clean and standardize location data
        self._clean_location_data(cleaning_summary)
        
        # 5. Standardize job type information
        self._standardize_job_types(cleaning_summary)
        
        # 6. Clean text fields
        self._clean_text_fields(cleaning_summary)
        
        # 7. Data validation and quality checks
        self._validate_data_quality(cleaning_summary)
        
        cleaning_summary['final_shape'] = self.df.shape
        cleaning_summary['records_retained'] = len(self.df) / len(self.raw_data) * 100
        
        logger.info(f"Data cleaning completed. Records retained: {cleaning_summary['records_retained']:.1f}%")
        return cleaning_summary
    
    def _standardize_column_names(self, summary: Dict):
        """Standardize column names to lowercase with underscores."""
        original_cols = self.df.columns.tolist()
        
        # Create mapping for column name standardization
        column_mapping = {}
        for col in original_cols:
            # Convert to lowercase, replace special characters with underscores
            new_col = re.sub(r'[^a-zA-Z0-9_]', '_', col.lower())
            # Remove multiple underscores
            new_col = re.sub(r'_+', '_', new_col).strip('_')
            column_mapping[col] = new_col
        
        self.df = self.df.rename(columns=column_mapping)
        summary['operations'].append(f"Standardized {len(column_mapping)} column names")
        logger.info("Column names standardized")
    
    def _handle_missing_values(self, summary: Dict):
        """Handle missing values with domain-specific strategies."""
        missing_before = self.df.isnull().sum().sum()
        
        # Strategy for different column types
        fill_strategies = {
            'rating': 'median',
            'location': 'Unknown',
            'description': '',
            'salary': 'Unknown',
            'company': 'Unknown Company',
            'positionname': 'Unknown Position',
            'position_name': 'Unknown Position'
        }
        
        for col, strategy in fill_strategies.items():
            if col in self.df.columns:
                if strategy == 'median':
                    self.df[col] = self.df[col].fillna(self.df[col].median())
                else:
                    self.df[col] = self.df[col].fillna(strategy)
        
        # Fill remaining missing values based on column type
        for col in self.df.columns:
            if self.df[col].isnull().any():
                if self.df[col].dtype in ['object', 'string']:
                    self.df[col] = self.df[col].fillna('Unknown')
                else:
                    self.df[col] = self.df[col].fillna(0)
        
        missing_after = self.df.isnull().sum().sum()
        summary['operations'].append(f"Handled missing values: {missing_before} → {missing_after}")
        logger.info(f"Missing values handled: {missing_before} → {missing_after}")
    
    def _parse_salary_data(self, summary: Dict):
        """Extract and standardize salary information from various formats."""
        if 'salary' not in self.df.columns:
            return
        
        # Initialize salary columns
        self.df['min_salary'] = np.nan
        self.df['max_salary'] = np.nan  
        self.df['avg_salary'] = np.nan
        self.df['salary_type'] = 'Unknown'
        self.df['salary_currency'] = 'USD'
        
        salary_patterns = {
            'annual': r'\$[\d,]+\s*-\s*\$[\d,]+\s*a?\s*year',
            'hourly': r'\$[\d.]+\s*/?hour',
            'daily': r'\$[\d,]+\s*/?day'
        }
        
        parsed_count = 0
        
        for idx, salary_str in enumerate(self.df['salary']):
            if pd.isna(salary_str) or salary_str in ['Unknown', '']:
                continue
            
            salary_str = str(salary_str).lower()
            
            # Extract all numeric values
            numbers = re.findall(r'\$?[\d,]+\.?\d*', salary_str)
            numbers = [float(re.sub(r'[,$]', '', num)) for num in numbers if num]
            
            if not numbers:
                continue
            
            # Determine salary type and convert to annual if needed
            if 'hour' in salary_str:
                self.df.at[idx, 'salary_type'] = 'Hourly'
                # Convert to annual (40 hours/week * 52 weeks)
                numbers = [num * 40 * 52 for num in numbers]
            elif 'day' in salary_str:
                self.df.at[idx, 'salary_type'] = 'Daily'  
                # Convert to annual (250 working days)
                numbers = [num * 250 for num in numbers]
            else:
                self.df.at[idx, 'salary_type'] = 'Annual'
            
            # Set salary values
            if len(numbers) >= 2:
                self.df.at[idx, 'min_salary'] = min(numbers)
                self.df.at[idx, 'max_salary'] = max(numbers)
                self.df.at[idx, 'avg_salary'] = np.mean(numbers)
            elif len(numbers) == 1:
                self.df.at[idx, 'avg_salary'] = numbers[0]
                
            parsed_count += 1
        
        # Remove unrealistic salaries (basic data validation)
        reasonable_range = (20000, 1000000)  # $20K to $1M annually
        mask = (
            (self.df['avg_salary'].between(reasonable_range[0], reasonable_range[1])) |
            (self.df['avg_salary'].isna())
        )
        outliers_removed = len(self.df) - mask.sum()
        self.df = self.df[mask].reset_index(drop=True)
        
        summary['operations'].append(f"Parsed {parsed_count} salary entries, removed {outliers_removed} outliers")
        logger.info(f"Salary parsing completed: {parsed_count} entries processed")
    
    def _clean_location_data(self, summary: Dict):
        """Clean and standardize location information."""
        if 'location' not in self.df.columns:
            return
        
        # Add remote work indicator
        remote_keywords = ['remote', 'work from home', 'wfh', 'telecommute', 'virtual']
        self.df['is_remote'] = self.df['location'].str.contains(
            '|'.join(remote_keywords), case=False, na=False
        )
        
        # Initialize location columns
        self.df['city'] = ''
        self.df['state'] = ''
        self.df['country'] = 'US'  # Assuming US-based dataset
        
        us_states = {
            'AL', 'AK', 'AZ', 'AR', 'CA', 'CO', 'CT', 'DE', 'FL', 'GA',
            'HI', 'ID', 'IL', 'IN', 'IA', 'KS', 'KY', 'LA', 'ME', 'MD',
            'MA', 'MI', 'MN', 'MS', 'MO', 'MT', 'NE', 'NV', 'NH', 'NJ',
            'NM', 'NY', 'NC', 'ND', 'OH', 'OK', 'OR', 'PA', 'RI', 'SC',
            'SD', 'TN', 'TX', 'UT', 'VT', 'VA', 'WA', 'WV', 'WI', 'WY'
        }
        
        for idx, location in enumerate(self.df['location']):
            if pd.isna(location) or location == 'Unknown':
                continue
            
            if self.df.at[idx, 'is_remote']:
                self.df.at[idx, 'city'] = 'Remote'
                self.df.at[idx, 'state'] = 'Remote'
                continue
            
            # Parse "City, State" format
            parts = str(location).split(',')
            if len(parts) >= 2:
                self.df.at[idx, 'city'] = parts[0].strip()
                
                # Extract state code
                state_part = parts[1].strip()
                state_match = re.search(r'\b[A-Z]{2}\b', state_part)
                if state_match and state_match.group() in us_states:
                    self.df.at[idx, 'state'] = state_match.group()
                else:
                    # Try to extract state name or code
                    self.df.at[idx, 'state'] = state_part[:20]  # Limit length
            else:
                self.df.at[idx, 'city'] = str(location)[:50]  # Limit length
        
        remote_count = self.df['is_remote'].sum()
        summary['operations'].append(f"Location data cleaned, {remote_count} remote positions identified")
        logger.info(f"Location cleaning completed. Remote positions: {remote_count}")
    
    def _standardize_job_types(self, summary: Dict):
        """Standardize job type information."""
        # Look for job type columns
        jobtype_cols = [col for col in self.df.columns if 'jobtype' in col.lower()]
        
        if jobtype_cols:
            # Use the first job type column as primary
            primary_col = jobtype_cols[0]
            self.df['primary_job_type'] = self.df[primary_col].fillna('Unknown')
        else:
            # Try to infer from other columns
            self.df['primary_job_type'] = 'Full-time'  # Default assumption
        
        # Standardize job type values
        job_type_mapping = {
            'full-time': 'Full-time',
            'fulltime': 'Full-time', 
            'part-time': 'Part-time',
            'parttime': 'Part-time',
            'contract': 'Contract',
            'contractor': 'Contract',
            'internship': 'Internship',
            'intern': 'Internship',
            'temporary': 'Temporary',
            'temp': 'Temporary'
        }
        
        self.df['primary_job_type'] = self.df['primary_job_type'].str.lower().map(
            lambda x: job_type_mapping.get(x, x) if pd.notna(x) else 'Unknown'
        )
        
        summary['operations'].append("Job types standardized")
        logger.info("Job type standardization completed")
    
    def _clean_text_fields(self, summary: Dict):
        """Clean and standardize text fields."""
        text_columns = ['description', 'company', 'positionname', 'position_name']
        
        for col in text_columns:
            if col in self.df.columns:
                # Remove extra whitespace and standardize
                self.df[col] = self.df[col].astype(str).str.strip()
                self.df[col] = self.df[col].replace('nan', '')
                
                # Limit length for very long descriptions
                if col == 'description':
                    self.df[col] = self.df[col].str[:5000]  # Limit to 5000 chars
        
        summary['operations'].append("Text fields cleaned and standardized")
        logger.info("Text field cleaning completed")
    
    def _validate_data_quality(self, summary: Dict):
        """Perform final data quality validation."""
        issues = []
        
        # Check for duplicate records
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            self.df = self.df.drop_duplicates().reset_index(drop=True)
            issues.append(f"Removed {duplicates} duplicate records")
        
        # Validate salary ranges
        if 'min_salary' in self.df.columns and 'max_salary' in self.df.columns:
            invalid_ranges = (self.df['min_salary'] > self.df['max_salary']).sum()
            if invalid_ranges > 0:
                issues.append(f"Found {invalid_ranges} invalid salary ranges")
        
        summary['operations'].extend(issues)
        if issues:
            logger.warning(f"Data quality issues found: {issues}")
        else:
            logger.info("Data quality validation passed")
    
    def engineer_features(self) -> Dict[str, any]:
        """
        Advanced feature engineering with comprehensive skill extraction.
        
        Returns:
            Dict: Summary of feature engineering operations
        """
        logger.info("=== STARTING FEATURE ENGINEERING ===")
        feature_summary = {'operations': []}
        
        # 1. Categorize job roles
        self._categorize_roles(feature_summary)
        
        # 2. Extract technical skills
        self._extract_skills_advanced(feature_summary)
        
        # 3. Company analysis features
        self._create_company_features(feature_summary)
        
        # 4. Seniority level extraction
        self._extract_seniority_level(feature_summary)
        
        # 5. Industry and domain features
        self._extract_industry_features(feature_summary)
        
        # 6. Experience level requirements
        self._extract_experience_requirements(feature_summary)
        
        # 7. Education requirements
        self._extract_education_requirements(feature_summary)
        
        logger.info("Feature engineering completed")
        return feature_summary
    
    def _categorize_roles(self, summary: Dict):
        """Categorize job roles with comprehensive mapping."""
        position_col = 'positionname' if 'positionname' in self.df.columns else 'position_name'
        if position_col not in self.df.columns:
            return
        
        role_keywords = {
            'Data Scientist': [
                'data scientist', 'scientist', 'research scientist',
                'applied scientist', 'principal scientist'
            ],
            'Machine Learning Engineer': [
                'ml engineer', 'machine learning engineer', 'ai engineer',
                'artificial intelligence engineer', 'deep learning engineer'
            ],
            'Data Engineer': [
                'data engineer', 'etl engineer', 'big data engineer',
                'data platform engineer', 'pipeline engineer'
            ],
            'Data Analyst': [
                'data analyst', 'business analyst', 'analytics',
                'reporting analyst', 'business intelligence'
            ],
            'Software Engineer': [
                'software engineer', 'developer', 'software developer',
                'backend engineer', 'frontend engineer', 'full stack'
            ],
            'Product Manager': [
                'product manager', 'product owner', 'product lead'
            ],
            'Manager/Director': [
                'manager', 'director', 'head of', 'vp', 'vice president',
                'chief', 'executive', 'team lead'
            ],
            'Consultant': [
                'consultant', 'advisory', 'specialist'
            ]
        }
        
        self.df['role_category'] = 'Other'
        
        for idx, title in enumerate(self.df[position_col]):
            if pd.isna(title):
                continue
            
            title_lower = str(title).lower()
            
            for category, keywords in role_keywords.items():
                if any(keyword in title_lower for keyword in keywords):
                    self.df.at[idx, 'role_category'] = category
                    break
        
        role_counts = self.df['role_category'].value_counts()
        summary['operations'].append(f"Categorized roles: {dict(role_counts)}")
        logger.info(f"Role categorization completed: {len(role_counts)} categories")
    
    def _extract_skills_advanced(self, summary: Dict):
        """Advanced skill extraction with categorization and weighting."""
        if 'description' not in self.df.columns:
            return
        
        # Create skill category columns
        skill_counts = {category: [] for category in self.skills_keywords.keys()}
        
        # Extract skills by category
        for idx, description in enumerate(self.df['description']):
            if pd.isna(description):
                continue
            
            desc_lower = str(description).lower()
            
            for category, skills in self.skills_keywords.items():
                category_count = 0
                for skill in skills:
                    # Use word boundaries for more accurate matching
                    pattern = r'\b' + re.escape(skill) + r'\b'
                    matches = len(re.findall(pattern, desc_lower))
                    category_count += matches
                
                skill_counts[category].append(category_count)
        
        # Add skill category columns to dataframe
        for category, counts in skill_counts.items():
            if len(counts) == len(self.df):
                self.df[f'skills_{category}'] = counts
        
        # Create overall skill metrics
        skill_cols = [col for col in self.df.columns if col.startswith('skills_')]
        if skill_cols:
            self.df['total_skills_mentioned'] = self.df[skill_cols].sum(axis=1)
            self.df['skill_diversity'] = (self.df[skill_cols] > 0).sum(axis=1)
        
        summary['operations'].append(f"Extracted {len(self.skills_keywords)} skill categories")
        logger.info(f"Advanced skill extraction completed: {len(skill_cols)} skill categories")
    
    def _create_company_features(self, summary: Dict):
        """Create company-related features."""
        if 'company' not in self.df.columns:
            return
        
        # Company job posting volume
        company_counts = self.df['company'].value_counts()
        self.df['company_job_count'] = self.df['company'].map(company_counts)
        
        # Categorize companies by hiring volume
        self.df['company_size_category'] = pd.cut(
            self.df['company_job_count'],
            bins=[0, 2, 10, 50, float('inf')],
            labels=['Small', 'Medium', 'Large', 'Enterprise']
        )
        
        # Company rating analysis
        if 'rating' in self.df.columns:
            company_ratings = self.df.groupby('company')['rating'].agg(['mean', 'count'])
            self.df['company_avg_rating'] = self.df['company'].map(company_ratings['mean'])
            self.df['company_rating_count'] = self.df['company'].map(company_ratings['count'])
        
        summary['operations'].append("Company features created")
        logger.info("Company feature engineering completed")
    
    def _extract_seniority_level(self, summary: Dict):
        """Extract seniority level from job titles."""
        position_col = 'positionname' if 'positionname' in self.df.columns else 'position_name'
        if position_col not in self.df.columns:
            return
        
        seniority_patterns = {
            'Executive': [
                'director', 'head of', 'chief', 'vp', 'vice president',
                'executive', 'principal director'
            ],
            'Senior': [
                'senior', 'sr', 'lead', 'principal', 'staff', 'architect'
            ],
            'Mid-Level': [
                'mid', 'intermediate', 'ii', '2', 'associate'
            ],
            'Junior': [
                'junior', 'jr', 'entry', 'entry-level', 'intern',
                'trainee', 'graduate', 'i', '1'
            ]
        }
        
        self.df['seniority_level'] = 'Mid-Level'  # Default
        
        for idx, title in enumerate(self.df[position_col]):
            if pd.isna(title):
                continue
            
            title_lower = str(title).lower()
            
            # Check in order of seniority (highest first)
            for level in ['Executive', 'Senior', 'Junior', 'Mid-Level']:
                if any(keyword in title_lower for keyword in seniority_patterns[level]):
                    self.df.at[idx, 'seniority_level'] = level
                    break
        
        summary['operations'].append("Seniority levels extracted")
        logger.info("Seniority level extraction completed")
    
    def _extract_industry_features(self, summary: Dict):
        """Extract industry and domain information."""
        if 'description' not in self.df.columns:
            return
        
        industry_keywords = {
            'Healthcare': ['healthcare', 'medical', 'hospital', 'pharma', 'biotech', 'clinical'],
            'Finance': ['finance', 'banking', 'fintech', 'investment', 'trading', 'insurance'],
            'Technology': ['tech', 'software', 'saas', 'platform', 'cloud', 'digital'],
            'E-commerce': ['ecommerce', 'e-commerce', 'retail', 'marketplace', 'shopping'],
            'Gaming': ['gaming', 'game', 'entertainment', 'media'],
            'Automotive': ['automotive', 'automobile', 'vehicle', 'transportation'],
            'Education': ['education', 'edtech', 'learning', 'university', 'academic'],
            'Government': ['government', 'federal', 'defense', 'military', 'public sector']
        }
        
        self.df['industry'] = 'General'
        
        for idx, description in enumerate(self.df['description']):
            if pd.isna(description):
                continue
            
            desc_lower = str(description).lower()
            company_lower = str(self.df.at[idx, 'company']).lower() if 'company' in self.df.columns else ''
            
            combined_text = f"{desc_lower} {company_lower}"
            
            for industry, keywords in industry_keywords.items():
                if any(keyword in combined_text for keyword in keywords):
                    self.df.at[idx, 'industry'] = industry
                    break
        
        summary['operations'].append("Industry classification completed")
        logger.info("Industry feature extraction completed")
    
    def _extract_experience_requirements(self, summary: Dict):
        """Extract experience requirements from job descriptions."""
        if 'description' not in self.df.columns:
            return
        
        self.df['min_years_experience'] = np.nan
        self.df['max_years_experience'] = np.nan
        
        for idx, description in enumerate(self.df['description']):
            if pd.isna(description):
                continue
            
            desc_lower = str(description).lower()
            
            # Look for experience patterns
            exp_patterns = [
                r'(\d+)\+?\s*years?\s*(?:of\s*)?experience',
                r'(\d+)\s*to\s*(\d+)\s*years?\s*experience',
                r'(\d+)-(\d+)\s*years?\s*experience',
                r'minimum\s*(\d+)\s*years?',
                r'at\s*least\s*(\d+)\s*years?'
            ]
            for pattern in exp_patterns:
                matches = re.findall(pattern, desc_lower)
                if matches:
                    if len(matches[0]) == 2:  # Range pattern (e.g., "3-5 years")
                        self.df.at[idx, 'min_years_experience'] = int(matches[0][0])
                        self.df.at[idx, 'max_years_experience'] = int(matches[0][1])
                    else:  # Single number pattern
                        years = int(matches[0])
                        self.df.at[idx, 'min_years_experience'] = years
                    break
        
        summary['operations'].append("Experience requirements extracted")
        logger.info("Experience requirement extraction completed")
    
    def _extract_education_requirements(self, summary: Dict):
        """Extract education requirements from job descriptions."""
        if 'description' not in self.df.columns:
            return
        
        education_levels = {
            'PhD': ['phd', 'ph.d', 'doctorate', 'doctoral'],
            'Masters': ['master', 'ms', 'm.s', 'mba', 'graduate degree'],
            'Bachelors': ['bachelor', 'bs', 'b.s', 'ba', 'b.a', 'undergraduate'],
            'High School': ['high school', 'hs', 'diploma']
        }
        
        self.df['education_requirement'] = 'Not Specified'
        
        for idx, description in enumerate(self.df['description']):
            if pd.isna(description):
                continue
            
            desc_lower = str(description).lower()
            
            # Check in order of education level (highest first)
            for level in ['PhD', 'Masters', 'Bachelors', 'High School']:
                if any(keyword in desc_lower for keyword in education_levels[level]):
                    self.df.at[idx, 'education_requirement'] = level
                    break
        
        summary['operations'].append("Education requirements extracted")
        logger.info("Education requirement extraction completed")
    
    def perform_comprehensive_eda(self) -> Dict[str, any]:
        """
        Perform comprehensive exploratory data analysis.
        
        Returns:
            Dict: Comprehensive analysis results and insights
        """
        logger.info("=== STARTING COMPREHENSIVE EDA ===")
        
        analysis_results = {
            'dataset_overview': self._analyze_dataset_overview(),
            'salary_analysis': self._analyze_salaries(),
            'location_analysis': self._analyze_locations(),
            'skills_analysis': self._analyze_skills(),
            'company_analysis': self._analyze_companies(),
            'role_analysis': self._analyze_roles(),
            'market_trends': self._analyze_market_trends()
        }
        
        # Generate key insights
        self.insights = self._generate_insights(analysis_results)
        
        logger.info("Comprehensive EDA completed")
        return analysis_results
    
    def _analyze_dataset_overview(self) -> Dict:
        """Analyze basic dataset characteristics."""
        overview = {
            'total_jobs': len(self.df),
            'unique_companies': self.df['company'].nunique() if 'company' in self.df.columns else 0,
            'unique_locations': self.df['location'].nunique() if 'location' in self.df.columns else 0,
            'date_range': 'Current dataset',
            'data_completeness': {}
        }
        
        # Calculate data completeness for key columns
        key_columns = ['company', 'location', 'salary', 'description']
        for col in key_columns:
            if col in self.df.columns:
                completeness = (1 - self.df[col].isnull().sum() / len(self.df)) * 100
                overview['data_completeness'][col] = f"{completeness:.1f}%"
        
        return overview
    
    def _analyze_salaries(self) -> Dict:
        """Comprehensive salary analysis."""
        if 'avg_salary' not in self.df.columns:
            return {'message': 'Salary data not available'}
        
        salary_data = self.df['avg_salary'].dropna()
        
        analysis = {
            'salary_stats': {
                'count': len(salary_data),
                'mean': salary_data.mean(),
                'median': salary_data.median(),
                'std': salary_data.std(),
                'min': salary_data.min(),
                'max': salary_data.max(),
                'q25': salary_data.quantile(0.25),
                'q75': salary_data.quantile(0.75)
            }
        }
        
        # Salary by role category
        if 'role_category' in self.df.columns:
            role_salaries = self.df.groupby('role_category')['avg_salary'].agg(['mean', 'median', 'count'])
            analysis['salary_by_role'] = role_salaries.to_dict('index')
        
        # Salary by seniority
        if 'seniority_level' in self.df.columns:
            seniority_salaries = self.df.groupby('seniority_level')['avg_salary'].agg(['mean', 'median', 'count'])
            analysis['salary_by_seniority'] = seniority_salaries.to_dict('index')
        
        # Salary by location (top 10)
        if 'location' in self.df.columns:
            location_salaries = self.df.groupby('location')['avg_salary'].agg(['mean', 'count']).sort_values('mean', ascending=False).head(10)
            analysis['salary_by_location'] = location_salaries.to_dict('index')
        
        return analysis
    
    def _analyze_locations(self) -> Dict:
        """Analyze job distribution by location."""
        if 'location' not in self.df.columns:
            return {'message': 'Location data not available'}
        
        location_counts = self.df['location'].value_counts().head(20)
        
        analysis = {
            'top_locations': location_counts.to_dict(),
            'remote_percentage': 0
        }
        
        # Remote work analysis
        if 'is_remote' in self.df.columns:
            remote_count = self.df['is_remote'].sum()
            analysis['remote_percentage'] = (remote_count / len(self.df)) * 100
            analysis['remote_vs_onsite'] = {
                'Remote': remote_count,
                'On-site': len(self.df) - remote_count
            }
        
        # State analysis
        if 'state' in self.df.columns:
            state_counts = self.df['state'].value_counts().head(10)
            analysis['top_states'] = state_counts.to_dict()
        
        return analysis
    
    def _analyze_skills(self) -> Dict:
        """Analyze skill requirements and trends."""
        skill_cols = [col for col in self.df.columns if col.startswith('skills_')]
        
        if not skill_cols:
            return {'message': 'Skill data not available'}
        
        analysis = {
            'most_demanded_skills': {},
            'skill_categories': {},
            'avg_skills_per_job': 0
        }
        
        # Analyze each skill category
        for col in skill_cols:
            category = col.replace('skills_', '')
            skill_data = self.df[col]
            
            analysis['skill_categories'][category] = {
                'jobs_requiring': (skill_data > 0).sum(),
                'avg_mentions': skill_data.mean(),
                'max_mentions': skill_data.max()
            }
        
        # Overall skill analysis
        if 'total_skills_mentioned' in self.df.columns:
            analysis['avg_skills_per_job'] = self.df['total_skills_mentioned'].mean()
        
        if 'skill_diversity' in self.df.columns:
            analysis['avg_skill_diversity'] = self.df['skill_diversity'].mean()
        
        return analysis
    
    def _analyze_companies(self) -> Dict:
        """Analyze company hiring patterns."""
        if 'company' not in self.df.columns:
            return {'message': 'Company data not available'}
        
        company_counts = self.df['company'].value_counts()
        
        analysis = {
            'top_hiring_companies': company_counts.head(20).to_dict(),
            'company_distribution': {
                'total_companies': len(company_counts),
                'companies_with_1_job': (company_counts == 1).sum(),
                'companies_with_5plus_jobs': (company_counts >= 5).sum()
            }
        }
        
        # Company size analysis
        if 'company_size_category' in self.df.columns:
            size_dist = self.df['company_size_category'].value_counts()
            analysis['company_size_distribution'] = size_dist.to_dict()
        
        # Company ratings analysis
        if 'rating' in self.df.columns:
            rating_stats = self.df['rating'].describe()
            analysis['rating_analysis'] = rating_stats.to_dict()
            
            # Top rated companies (with multiple jobs)
            company_ratings = self.df.groupby('company').agg({
                'rating': 'mean',
                'company': 'count'
            }).rename(columns={'company': 'job_count'})
            
            top_rated = company_ratings[company_ratings['job_count'] >= 3].sort_values('rating', ascending=False).head(10)
            analysis['top_rated_companies'] = top_rated.to_dict('index')
        
        return analysis
    
    def _analyze_roles(self) -> Dict:
        """Analyze job role distributions and characteristics."""
        analysis = {}
        
        # Role category distribution
        if 'role_category' in self.df.columns:
            role_dist = self.df['role_category'].value_counts()
            analysis['role_distribution'] = role_dist.to_dict()
        
        # Seniority level distribution
        if 'seniority_level' in self.df.columns:
            seniority_dist = self.df['seniority_level'].value_counts()
            analysis['seniority_distribution'] = seniority_dist.to_dict()
        
        # Job type distribution
        if 'primary_job_type' in self.df.columns:
            jobtype_dist = self.df['primary_job_type'].value_counts()
            analysis['job_type_distribution'] = jobtype_dist.to_dict()
        
        # Industry distribution
        if 'industry' in self.df.columns:
            industry_dist = self.df['industry'].value_counts()
            analysis['industry_distribution'] = industry_dist.to_dict()
        
        # Education requirements
        if 'education_requirement' in self.df.columns:
            edu_dist = self.df['education_requirement'].value_counts()
            analysis['education_requirements'] = edu_dist.to_dict()
        
        return analysis
    
    def _analyze_market_trends(self) -> Dict:
        """Analyze market trends and patterns."""
        trends = {}
        
        # Skills in demand trends
        skill_cols = [col for col in self.df.columns if col.startswith('skills_')]
        if skill_cols:
            skill_demand = {}
            for col in skill_cols:
                category = col.replace('skills_', '')
                jobs_with_skill = (self.df[col] > 0).sum()
                skill_demand[category] = (jobs_with_skill / len(self.df)) * 100
            
            trends['skill_demand_percentage'] = dict(sorted(skill_demand.items(), key=lambda x: x[1], reverse=True))
        
        # Remote work trends
        if 'is_remote' in self.df.columns:
            remote_by_role = self.df.groupby('role_category')['is_remote'].mean() * 100
            trends['remote_work_by_role'] = remote_by_role.to_dict()
        
        # Experience requirements trends
        if 'min_years_experience' in self.df.columns:
            exp_stats = self.df['min_years_experience'].describe()
            trends['experience_requirements'] = exp_stats.to_dict()
        
        return trends
    
    def _generate_insights(self, analysis_results: Dict) -> Dict:
        """Generate actionable business insights from analysis."""
        insights = {
            'key_findings': [],
            'recommendations': [],
            'market_opportunities': []
        }
        
        # Salary insights
        if 'salary_analysis' in analysis_results and 'salary_stats' in analysis_results['salary_analysis']:
            salary_stats = analysis_results['salary_analysis']['salary_stats']
            insights['key_findings'].append(
                f"Average salary across all positions is ${salary_stats['mean']:,.0f} with a median of ${salary_stats['median']:,.0f}"
            )
        
        # Skills insights
        if 'skills_analysis' in analysis_results and 'skill_categories' in analysis_results['skills_analysis']:
            skill_data = analysis_results['skills_analysis']['skill_categories']
            most_demanded = max(skill_data.items(), key=lambda x: x[1]['jobs_requiring'])
            insights['key_findings'].append(
                f"Most in-demand skill category is '{most_demanded[0]}' required in {most_demanded[1]['jobs_requiring']} positions"
            )
        
        # Location insights
        if 'location_analysis' in analysis_results and 'remote_percentage' in analysis_results['location_analysis']:
            remote_pct = analysis_results['location_analysis']['remote_percentage']
            insights['key_findings'].append(
                f"Remote work is offered in {remote_pct:.1f}% of positions"
            )
        
        # Generate recommendations
        insights['recommendations'] = [
            "Focus skill development on the most in-demand technical competencies",
            "Consider geographic flexibility to access higher-paying markets",
            "Leverage remote work opportunities to expand job search radius",
            "Target companies with strong hiring patterns for better opportunities"
        ]
        
        return insights
    
    def create_professional_visualizations(self):
        """Create comprehensive professional visualizations."""
        logger.info("Creating professional visualizations...")
        
        # Set up the plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Create figure with subplots
        fig = plt.figure(figsize=(20, 24))
        
        # 1. Salary Distribution
        if 'avg_salary' in self.df.columns:
            ax1 = plt.subplot(4, 3, 1)
            salary_data = self.df['avg_salary'].dropna()
            sns.histplot(salary_data, bins=30, kde=True, ax=ax1)
            ax1.set_title('Salary Distribution', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Annual Salary ($)')
            ax1.axvline(salary_data.mean(), color='red', linestyle='--', label=f'Mean: ${salary_data.mean():,.0f}')
            ax1.legend()
        
        # 2. Top Companies by Job Count
        if 'company' in self.df.columns:
            ax2 = plt.subplot(4, 3, 2)
            top_companies = self.df['company'].value_counts().head(10)
            top_companies.plot(kind='barh', ax=ax2)
            ax2.set_title('Top 10 Hiring Companies', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Number of Job Postings')
        
        # 3. Role Category Distribution
        if 'role_category' in self.df.columns:
            ax3 = plt.subplot(4, 3, 3)
            role_counts = self.df['role_category'].value_counts()
            ax3.pie(role_counts.values, labels=role_counts.index, autopct='%1.1f%%')
            ax3.set_title('Job Role Distribution', fontsize=14, fontweight='bold')
        
        # 4. Salary by Role Category
        if 'role_category' in self.df.columns and 'avg_salary' in self.df.columns:
            ax4 = plt.subplot(4, 3, 4)
            role_salary = self.df.groupby('role_category')['avg_salary'].median().sort_values(ascending=True)
            role_salary.plot(kind='barh', ax=ax4)
            ax4.set_title('Median Salary by Role', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Median Annual Salary ($)')
        
        # 5. Top Locations
        if 'location' in self.df.columns:
            ax5 = plt.subplot(4, 3, 5)
            top_locations = self.df['location'].value_counts().head(10)
            top_locations.plot(kind='barh', ax=ax5)
            ax5.set_title('Top 10 Job Locations', fontsize=14, fontweight='bold')
            ax5.set_xlabel('Number of Jobs')
        
        # 6. Skills Demand Analysis
        skill_cols = [col for col in self.df.columns if col.startswith('skills_')]
        if skill_cols:
            ax6 = plt.subplot(4, 3, 6)
            skill_demand = {}
            for col in skill_cols:
                category = col.replace('skills_', '').replace('_', ' ').title()
                jobs_with_skill = (self.df[col] > 0).sum()
                skill_demand[category] = (jobs_with_skill / len(self.df)) * 100
            
            skill_df = pd.DataFrame(list(skill_demand.items()), columns=['Skill', 'Percentage'])
            skill_df = skill_df.sort_values('Percentage', ascending=True)
            skill_df.plot(x='Skill', y='Percentage', kind='barh', ax=ax6)
            ax6.set_title('Skills Demand (%)', fontsize=14, fontweight='bold')
            ax6.set_xlabel('Percentage of Jobs Requiring Skill')
        
        # 7. Seniority Level Distribution
        if 'seniority_level' in self.df.columns:
            ax7 = plt.subplot(4, 3, 7)
            seniority_counts = self.df['seniority_level'].value_counts()
            seniority_counts.plot(kind='bar', ax=ax7)
            ax7.set_title('Seniority Level Distribution', fontsize=14, fontweight='bold')
            ax7.set_ylabel('Number of Jobs')
            ax7.tick_params(axis='x', rotation=45)
        
        # 8. Remote vs On-site
        if 'is_remote' in self.df.columns:
            ax8 = plt.subplot(4, 3, 8)
            remote_counts = self.df['is_remote'].value_counts()
            labels = ['On-site', 'Remote']
            ax8.pie(remote_counts.values, labels=labels, autopct='%1.1f%%')
            ax8.set_title('Remote vs On-site Jobs', fontsize=14, fontweight='bold')
        
        # 9. Company Ratings Distribution
        if 'rating' in self.df.columns:
            ax9 = plt.subplot(4, 3, 9)
            rating_data = self.df['rating'].dropna()
            sns.histplot(rating_data, bins=20, kde=True, ax=ax9)
            ax9.set_title('Company Ratings Distribution', fontsize=14, fontweight='bold')
            ax9.set_xlabel('Company Rating')
        
        # 10. Industry Distribution
        if 'industry' in self.df.columns:
            ax10 = plt.subplot(4, 3, 10)
            industry_counts = self.df['industry'].value_counts()
            industry_counts.plot(kind='bar', ax=ax10)
            ax10.set_title('Industry Distribution', fontsize=14, fontweight='bold')
            ax10.set_ylabel('Number of Jobs')
            ax10.tick_params(axis='x', rotation=45)
        
        # 11. Education Requirements
        if 'education_requirement' in self.df.columns:
            ax11 = plt.subplot(4, 3, 11)
            edu_counts = self.df['education_requirement'].value_counts()
            edu_counts.plot(kind='bar', ax=ax11)
            ax11.set_title('Education Requirements', fontsize=14, fontweight='bold')
            ax11.set_ylabel('Number of Jobs')
            ax11.tick_params(axis='x', rotation=45)
        
        # 12. Correlation Heatmap (for numerical columns)
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 3:
            ax12 = plt.subplot(4, 3, 12)
            correlation_matrix = self.df[numeric_cols].corr()
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=ax12)
            ax12.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
        logger.info("Professional visualizations created successfully")
    
    def generate_executive_report(self) -> str:
        """Generate a comprehensive executive summary report."""
        if not hasattr(self, 'insights') or not self.insights:
            logger.warning("No insights available. Run perform_comprehensive_eda() first.")
            return "Please run the analysis first to generate insights."
        
        report = f"""
==========================================================
                JOB MARKET ANALYSIS REPORT
==========================================================
Generated on: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Dataset: {len(self.df):,} job postings analyzed

EXECUTIVE SUMMARY
==========================================================
"""
        
        # Add key findings
        if 'key_findings' in self.insights:
            report += "\nKEY FINDINGS:\n"
            for i, finding in enumerate(self.insights['key_findings'], 1):
                report += f"{i}. {finding}\n"
        
        # Add dataset overview
        if hasattr(self, 'df'):
            report += f"\nDATASET OVERVIEW:\n"
            report += f"• Total Job Postings: {len(self.df):,}\n"
            if 'company' in self.df.columns:
                report += f"• Unique Companies: {self.df['company'].nunique():,}\n"
            if 'location' in self.df.columns:
                report += f"• Unique Locations: {self.df['location'].nunique():,}\n"
        
        # Add salary analysis
        if 'avg_salary' in self.df.columns:
            salary_data = self.df['avg_salary'].dropna()
            if len(salary_data) > 0:
                report += f"\nSALARY ANALYSIS:\n"
                report += f"• Average Salary: ${salary_data.mean():,.0f}\n"
                report += f"• Median Salary: ${salary_data.median():,.0f}\n"
                report += f"• Salary Range: ${salary_data.min():,.0f} - ${salary_data.max():,.0f}\n"
        
        # Add recommendations
        if 'recommendations' in self.insights:
            report += "\nRECOMMENDATIONS:\n"
            for i, rec in enumerate(self.insights['recommendations'], 1):
                report += f"{i}. {rec}\n"
        
        report += "\n=========================================================="
        
        return report
    
    def export_results(self, output_dir: str = "job_analysis_results"):
        """Export analysis results to files."""
        logger.info(f"Exporting results to {output_dir}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Export cleaned dataset
        self.df.to_csv(f"{output_dir}/cleaned_dataset.csv", index=False)
        logger.info("Cleaned dataset exported")
        
        # Export insights
        if hasattr(self, 'insights'):
            with open(f"{output_dir}/insights.json", 'w') as f:
                json.dump(self.insights, f, indent=2, default=str)
            logger.info("Insights exported")
        
        # Export executive report
        report = self.generate_executive_report()
        with open(f"{output_dir}/executive_report.txt", 'w') as f:
            f.write(report)
        logger.info("Executive report exported")
        
        logger.info(f"All results exported to {output_dir}")

def run_complete_analysis():
    """
    Run the complete job market analysis pipeline.
    
    This function demonstrates the full capabilities of the JobMarketAnalyzer
    including data loading, cleaning, feature engineering, analysis, and visualization.
    """
    print("🚀 Starting Comprehensive Job Market Analysis")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = JobMarketAnalyzer()
    
    # Load data
    print("\n📁 Loading data...")
    if not analyzer.load_data():
        print("❌ Failed to load data. Please check file paths.")
        return
    
    # Clean data
    print("\n🧹 Cleaning data...")
    cleaning_summary = analyzer.clean_data()
    print(f"✅ Data cleaning completed. {cleaning_summary['records_retained']:.1f}% of records retained.")
    
    # Engineer features
    print("\n⚙️ Engineering features...")
    feature_summary = analyzer.engineer_features()
    print(f"✅ Feature engineering completed. {len(feature_summary['operations'])} operations performed.")
    
    # Perform comprehensive analysis
    print("\n📊 Performing comprehensive analysis...")
    analysis_results = analyzer.perform_comprehensive_eda()
    print("✅ Analysis completed.")
    
    # Generate visualizations
    print("\n📈 Creating visualizations...")
    analyzer.create_professional_visualizations()
    print("✅ Visualizations created.")
    
    # Generate and display executive report
    print("\n📋 Generating executive report...")
    report = analyzer.generate_executive_report()
    print(report)
    
    # Export results
    print("\n💾 Exporting results...")
    analyzer.export_results()
    print("✅ Results exported successfully.")
    
    print("\n🎉 Analysis complete! Check the 'job_analysis_results' folder for all outputs.")
    
    return analyzer

# Example usage and demonstration
if __name__ == "__main__":
    # Run the complete analysis
    analyzer = run_complete_analysis()
    
    # Additional analysis examples
    if analyzer and analyzer.df is not None:
        print("\n" + "="*60)
        print("ADDITIONAL INSIGHTS")
        print("="*60)
        
        # Display top skills in demand
        skill_cols = [col for col in analyzer.df.columns if col.startswith('skills_')]
        if skill_cols:
            print("\nTop Skills in Demand:")
            for col in skill_cols[:5]:  # Top 5 skill categories
                category = col.replace('skills_', '').replace('_', ' ').title()
                jobs_with_skill = (analyzer.df[col] > 0).sum()
                percentage = (jobs_with_skill / len(analyzer.df)) * 100
                print(f"• {category}: {jobs_with_skill} jobs ({percentage:.1f}%)")
        
        # Display salary insights by role
        if 'role_category' in analyzer.df.columns and 'avg_salary' in analyzer.df.columns:
            print("\nMedian Salary by Role:")
            role_salaries = analyzer.df.groupby('role_category')['avg_salary'].median().sort_values(ascending=False)
            for role, salary in role_salaries.head().items():
                print(f"• {role}: ${salary:,.0f}")
        
        # Display remote work statistics
        if 'is_remote' in analyzer.df.columns:
            remote_count = analyzer.df['is_remote'].sum()
            remote_percentage = (remote_count / len(analyzer.df)) * 100
            print(f"\nRemote Work Availability: {remote_count} jobs ({remote_percentage:.1f}%)")
            
            if 'role_category' in analyzer.df.columns:
                print("Remote Work by Role:")
                remote_by_role = analyzer.df.groupby('role_category')['is_remote'].mean() * 100
                for role, percentage in remote_by_role.sort_values(ascending=False).items():
                    print(f"• {role}: {percentage:.1f}%")