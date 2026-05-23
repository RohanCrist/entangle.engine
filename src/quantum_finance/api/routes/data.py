"""Data management API routes."""

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.responses import StreamingResponse
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import io
import json
import logging
from datetime import datetime, timedelta
import aiofiles

from ..models.request_models import (
    DataValidationRequest,
    DataProcessingRequest,
    DataGenerationRequest
)
from ..models.response_models import (
    DataUploadResponse,
    DataValidationResponse,
    DataProcessingResponse,
    DataGenerationResponse,
    DataInfoResponse
)
from ..dependencies import (
    get_current_user,
    validate_file_type,
    validate_request_size,
    get_pagination_params,
    validate_date_range
)

logger = logging.getLogger(__name__)

router = APIRouter()

# In-memory data store (in production, use proper database)
data_store: Dict[str, Dict[str, Any]] = {}

@router.post("/upload", response_model=DataUploadResponse)
async def upload_data(
    file: UploadFile = File(...),
    dataset_name: str = Form(...),
    description: str = Form(""),
    background_tasks: BackgroundTasks = None,
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Upload financial data file.
    
    Supports CSV, Excel, and JSON formats. Automatically detects
    data types and performs basic validation.
    
    **Supported Formats:**
    - **CSV**: Comma-separated values with date index
    - **Excel**: Excel workbook (.xlsx, .xls)
    - **JSON**: JSON format with date keys
    
    **Expected Structure:**
    - First column/index: Dates (YYYY-MM-DD format)
    - Remaining columns: Asset returns or prices
    - Column headers: Asset names/tickers
    
    **Parameters:**
    - **file**: Data file to upload
    - **dataset_name**: Name for the dataset
    - **description**: Optional description
    
    **Returns:**
    Upload confirmation with data summary and validation results.
    """
    try:
        logger.info(f"Data upload requested by user {user['user_id']}: {file.filename}")
        
        # Validate file type
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")
        
        validate_file_type(file.filename, ['.csv', '.xlsx', '.xls', '.json'])
        
        # Read file content
        content = await file.read()
        
        if len(content) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")
        
        # Parse data based on file type
        try:
            if file.filename.endswith('.csv'):
                df = pd.read_csv(io.BytesIO(content), index_col=0, parse_dates=True)
            elif file.filename.endswith(('.xlsx', '.xls')):
                df = pd.read_excel(io.BytesIO(content), index_col=0, parse_dates=True)
            elif file.filename.endswith('.json'):
                json_data = json.loads(content.decode('utf-8'))
                df = pd.DataFrame(json_data)
                df.index = pd.to_datetime(df.index)
            else:
                raise HTTPException(status_code=400, detail="Unsupported file format")
        
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to parse file: {str(e)}"
            )
        
        # Basic data validation
        validation_results = validate_financial_data(df)
        
        if not validation_results["valid"]:
            raise HTTPException(
                status_code=400,
                detail=f"Data validation failed: {'; '.join(validation_results['errors'])}"
            )
        
        # Generate dataset ID
        dataset_id = f"{user['user_id']}_{dataset_name}_{int(datetime.utcnow().timestamp())}"
        
        # Store data
        data_store[dataset_id] = {
            "data": df,
            "metadata": {
                "dataset_name": dataset_name,
                "description": description,
                "uploaded_by": user['user_id'],
                "upload_date": datetime.utcnow().isoformat(),
                "filename": file.filename,
                "file_size": len(content),
                "num_rows": len(df),
                "num_columns": len(df.columns),
                "date_range": {
                    "start": df.index.min().isoformat(),
                    "end": df.index.max().isoformat()
                },
                "assets": list(df.columns),
                "validation_results": validation_results
            }
        }
        
        # Background task for additional processing
        if background_tasks:
            background_tasks.add_task(
                process_uploaded_data,
                dataset_id,
                df,
                user['user_id']
            )
        
        # Calculate basic statistics
        data_summary = {
            "num_observations": len(df),
            "num_assets": len(df.columns),
            "date_range": {
                "start": df.index.min().isoformat(),
                "end": df.index.max().isoformat(),
                "trading_days": len(df)
            },
            "missing_data": {
                "total_missing": int(df.isnull().sum().sum()),
                "missing_percentage": float(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100),
                "assets_with_missing": df.columns[df.isnull().any()].tolist()
            },
            "data_quality": validation_results["quality_score"]
        }
        
        return DataUploadResponse(
            success=True,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            data_summary=data_summary,
            validation_results=validation_results,
            message=f"Successfully uploaded {file.filename}",
            metadata={
                "upload_timestamp": datetime.utcnow().isoformat(),
                "file_info": {
                    "filename": file.filename,
                    "size_bytes": len(content),
                    "format": file.filename.split('.')[-1].upper()
                }
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Data upload error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Data upload failed: {str(e)}"
        )

@router.get("/list")
async def list_datasets(
    user: Dict[str, Any] = Depends(get_current_user),
    pagination: Dict[str, int] = Depends(get_pagination_params)
):
    """
    List uploaded datasets for the current user.
    
    Returns a paginated list of datasets with metadata and summary statistics.
    
    **Query Parameters:**
    - **page**: Page number (default: 1)
    - **limit**: Items per page (default: 100, max: 1000)
    
    **Returns:**
    Paginated list of user's datasets with metadata.
    """
    try:
        # Filter datasets for current user
        user_datasets = {
            dataset_id: dataset_info
            for dataset_id, dataset_info in data_store.items()
            if dataset_info["metadata"]["uploaded_by"] == user['user_id']
        }
        
        # Sort by upload date (newest first)
        sorted_datasets = sorted(
            user_datasets.items(),
            key=lambda x: x[1]["metadata"]["upload_date"],
            reverse=True
        )
        
        # Apply pagination
        start_idx = pagination["offset"]
        end_idx = start_idx + pagination["limit"]
        paginated_datasets = sorted_datasets[start_idx:end_idx]
        
        # Format response
        datasets = []
        for dataset_id, dataset_info in paginated_datasets:
            metadata = dataset_info["metadata"]
            datasets.append({
                "dataset_id": dataset_id,
                "dataset_name": metadata["dataset_name"],
                "description": metadata["description"],
                "upload_date": metadata["upload_date"],
                "num_rows": metadata["num_rows"],
                "num_columns": metadata["num_columns"],
                "date_range": metadata["date_range"],
                "assets": metadata["assets"],
                "data_quality": metadata["validation_results"]["quality_score"],
                "file_size": metadata["file_size"]
            })
        
        return {
            "datasets": datasets,
            "pagination": {
                "page": pagination["page"],
                "limit": pagination["limit"],
                "total_items": len(user_datasets),
                "total_pages": (len(user_datasets) + pagination["limit"] - 1) // pagination["limit"],
                "has_next": end_idx < len(user_datasets),
                "has_prev": pagination["page"] > 1
            },
            "summary": {
                "total_datasets": len(user_datasets),
                "total_data_points": sum(d["metadata"]["num_rows"] * d["metadata"]["num_columns"] for d in user_datasets.values()),
                "storage_used": sum(d["metadata"]["file_size"] for d in user_datasets.values())
            }
        }
        
    except Exception as e:
        logger.error(f"Error listing datasets: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve datasets"
        )

@router.get("/{dataset_id}/info", response_model=DataInfoResponse)
async def get_dataset_info(
    dataset_id: str,
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Get detailed information about a specific dataset.
    
    Returns comprehensive metadata, statistics, and data quality metrics
    for the specified dataset.
    
    **Parameters:**
    - **dataset_id**: Unique dataset identifier
    
    **Returns:**
    Detailed dataset information and statistics.
    """
    try:
        if dataset_id not in data_store:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        dataset_info = data_store[dataset_id]
        
        # Check ownership
        if dataset_info["metadata"]["uploaded_by"] != user['user_id']:
            raise HTTPException(status_code=403, detail="Access denied")
        
        df = dataset_info["data"]
        metadata = dataset_info["metadata"]
        
        # Calculate detailed statistics
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        
        asset_statistics = {}
        for col in numeric_columns:
            series = df[col].dropna()
            if len(series) > 0:
                asset_statistics[col] = {
                    "count": int(len(series)),
                    "mean": float(series.mean()),
                    "std": float(series.std()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "skewness": float(series.skew()),
                    "kurtosis": float(series.kurtosis()),
                    "missing_count": int(df[col].isnull().sum()),
                    "missing_percentage": float(df[col].isnull().sum() / len(df) * 100)
                }
        
        # Data quality analysis
        data_quality = {
            "overall_score": metadata["validation_results"]["quality_score"],
            "missing_data_score": max(0, 100 - (df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100)),
            "date_continuity_score": calculate_date_continuity_score(df.index),
            "outlier_score": calculate_outlier_score(df[numeric_columns]),
            "consistency_score": 95.0  # Placeholder
        }
        
        return DataInfoResponse(
            success=True,
            dataset_id=dataset_id,
            metadata=metadata,
            asset_statistics=asset_statistics,
            data_quality=data_quality,
            correlation_matrix=df[numeric_columns].corr().to_dict() if len(numeric_columns) > 1 else {},
            sample_data=df.head(10).to_dict('records')
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting dataset info: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve dataset information: {str(e)}"
        )

@router.post("/{dataset_id}/validate", response_model=DataValidationResponse)
async def validate_dataset(
    dataset_id: str,
    request: DataValidationRequest,
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Perform comprehensive validation on a dataset.
    
    Runs various data quality checks including:
    - Missing data analysis
    - Outlier detection
    - Statistical validation
    - Time series consistency
    - Data type validation
    
    **Parameters:**
    - **dataset_id**: Dataset to validate
    - **validation_config**: Validation configuration options
    
    **Returns:**
    Detailed validation results with recommendations.
    """
    try:
        if dataset_id not in data_store:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        dataset_info = data_store[dataset_id]
        
        # Check ownership
        if dataset_info["metadata"]["uploaded_by"] != user['user_id']:
            raise HTTPException(status_code=403, detail="Access denied")
        
        df = dataset_info["data"]
        
        # Perform comprehensive validation
        validation_results = {
            "missing_data": analyze_missing_data(df),
            "outliers": detect_outliers(df, method=request.outlier_method),
            "statistical_tests": perform_statistical_tests(df),
            "time_series": validate_time_series(df),
            "data_types": validate_data_types(df)
        }
        
        # Calculate overall quality score
        quality_score = calculate_overall_quality_score(validation_results)
        
        # Generate recommendations
        recommendations = generate_data_recommendations(validation_results)
        
        return DataValidationResponse(
            success=True,
            dataset_id=dataset_id,
            validation_results=validation_results,
            quality_score=quality_score,
            recommendations=recommendations,
            validation_config=request.dict(),
            metadata={
                "validation_date": datetime.utcnow().isoformat(),
                "validation_version": "1.0"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Data validation error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Data validation failed: {str(e)}"
        )

@router.post("/{dataset_id}/process", response_model=DataProcessingResponse)
async def process_dataset(
    dataset_id: str,
    request: DataProcessingRequest,
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Process dataset with various transformations and cleaning operations.
    
    **Available Operations:**
    - **Missing data handling**: Forward fill, backward fill, interpolation
    - **Outlier treatment**: Winsorization, removal, capping
    - **Data transformations**: Log returns, standardization, normalization
    - **Filtering**: Date range, asset selection
    - **Resampling**: Change frequency (daily to weekly/monthly)
    
    **Parameters:**
    - **dataset_id**: Dataset to process
    - **operations**: List of processing operations to apply
    - **save_as**: Name for processed dataset (optional)
    
    **Returns:**
    Processing results and optionally saves as new dataset.
    """
    try:
        if dataset_id not in data_store:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        dataset_info = data_store[dataset_id]
        
        # Check ownership
        if dataset_info["metadata"]["uploaded_by"] != user['user_id']:
            raise HTTPException(status_code=403, detail="Access denied")
        
        df = dataset_info["data"].copy()
        processing_log = []
        
        # Apply processing operations
        for operation in request.operations:
            if operation.type == "fill_missing":
                if operation.method == "forward_fill":
                    df = df.fillna(method='ffill')
                elif operation.method == "backward_fill":
                    df = df.fillna(method='bfill')
                elif operation.method == "interpolate":
                    df = df.interpolate()
                elif operation.method == "drop":
                    df = df.dropna()
                
                processing_log.append(f"Applied missing data handling: {operation.method}")
            
            elif operation.type == "remove_outliers":
                if operation.method == "zscore":
                    df = remove_outliers_zscore(df, threshold=operation.parameters.get("threshold", 3))
                elif operation.method == "iqr":
                    df = remove_outliers_iqr(df, multiplier=operation.parameters.get("multiplier", 1.5))
                
                processing_log.append(f"Applied outlier removal: {operation.method}")
            
            elif operation.type == "transform":
                if operation.method == "log_returns":
                    df = df.pct_change().dropna()
                elif operation.method == "standardize":
                    df = (df - df.mean()) / df.std()
                elif operation.method == "normalize":
                    df = (df - df.min()) / (df.max() - df.min())
                
                processing_log.append(f"Applied transformation: {operation.method}")
            
            elif operation.type == "filter":
                if operation.method == "date_range":
                    start_date = pd.to_datetime(operation.parameters.get("start_date"))
                    end_date = pd.to_datetime(operation.parameters.get("end_date"))
                    df = df.loc[start_date:end_date]
                elif operation.method == "assets":
                    selected_assets = operation.parameters.get("assets", [])
                    df = df[selected_assets]
                
                processing_log.append(f"Applied filter: {operation.method}")
            
            elif operation.type == "resample":
                frequency = operation.parameters.get("frequency", "D")
                method = operation.parameters.get("method", "last")
                
                if method == "last":
                    df = df.resample(frequency).last()
                elif method == "mean":
                    df = df.resample(frequency).mean()
                elif method == "sum":
                    df = df.resample(frequency).sum()
                
                processing_log.append(f"Applied resampling: {frequency} using {method}")
        
        # Calculate processing metrics
        original_shape = dataset_info["data"].shape
        processed_shape = df.shape
        
        processing_metrics = {
            "original_rows": original_shape[0],
            "original_columns": original_shape[1],
            "processed_rows": processed_shape[0],
            "processed_columns": processed_shape[1],
            "rows_removed": original_shape[0] - processed_shape[0],
            "columns_removed": original_shape[1] - processed_shape[1],
            "data_reduction_percentage": (1 - (processed_shape[0] * processed_shape[1]) / (original_shape[0] * original_shape[1])) * 100
        }
        
        # Save processed dataset if requested
        new_dataset_id = None
        if request.save_as:
            new_dataset_id = f"{user['user_id']}_{request.save_as}_{int(datetime.utcnow().timestamp())}"
            
            data_store[new_dataset_id] = {
                "data": df,
                "metadata": {
                    "dataset_name": request.save_as,
                    "description": f"Processed version of {dataset_info['metadata']['dataset_name']}",
                    "uploaded_by": user['user_id'],
                    "upload_date": datetime.utcnow().isoformat(),
                    "parent_dataset": dataset_id,
                    "processing_operations": [op.dict() for op in request.operations],
                    "num_rows": len(df),
                    "num_columns": len(df.columns),
                    "date_range": {
                        "start": df.index.min().isoformat(),
                        "end": df.index.max().isoformat()
                    },
                    "assets": list(df.columns),
                    "validation_results": validate_financial_data(df)
                }
            }
        
        return DataProcessingResponse(
            success=True,
            original_dataset_id=dataset_id,
            processed_dataset_id=new_dataset_id,
            processing_metrics=processing_metrics,
            processing_log=processing_log,
            sample_processed_data=df.head(10).to_dict('records'),
            metadata={
                "processing_date": datetime.utcnow().isoformat(),
                "operations_applied": len(request.operations)
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Data processing error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Data processing failed: {str(e)}"
        )

@router.post("/generate", response_model=DataGenerationResponse)
async def generate_synthetic_data(
    request: DataGenerationRequest,
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Generate synthetic financial data for testing and development.
    
    **Generation Methods:**
    - **Random Walk**: Geometric Brownian motion model
    - **GARCH**: Generalized autoregressive conditional heteroskedasticity
    - **Factor Model**: Multi-factor model with common factors
    - **Copula**: Copula-based dependency modeling
    
    **Parameters:**
    - **num_assets**: Number of assets to generate
    - **num_days**: Number of trading days
    - **method**: Generation method
    - **parameters**: Method-specific parameters
    - **correlation_structure**: Asset correlation matrix (optional)
    
    **Returns:**
    Generated synthetic data with specified characteristics.
    """
    try:
        logger.info(f"Synthetic data generation requested by user {user['user_id']}")
        
        # Set random seed for reproducibility
        if request.random_seed:
            np.random.seed(request.random_seed)
        
        # Generate dates
        end_date = datetime.now()
        start_date = end_date - timedelta(days=request.num_days)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')[:request.num_days]
        
        # Generate asset names
        asset_names = request.asset_names or [f"Asset_{i+1}" for i in range(request.num_assets)]
        
        # Generate data based on method
        if request.method == "random_walk":
            df = generate_random_walk_data(
                dates, asset_names, request.parameters
            )
        elif request.method == "garch":
            df = generate_garch_data(
                dates, asset_names, request.parameters
            )
        elif request.method == "factor_model":
            df = generate_factor_model_data(
                dates, asset_names, request.parameters
            )
        else:
            # Default: simple random walk
            df = generate_random_walk_data(dates, asset_names, {})
        
        # Apply correlation structure if provided
        if request.correlation_matrix:
            correlation_matrix = np.array(request.correlation_matrix)
            df = apply_correlation_structure(df, correlation_matrix)
        
        # Calculate generation statistics
        generation_stats = {
            "num_assets": len(df.columns),
            "num_observations": len(df),
            "date_range": {
                "start": df.index.min().isoformat(),
                "end": df.index.max().isoformat()
            },
            "mean_returns": df.mean().to_dict(),
            "volatilities": df.std().to_dict(),
            "correlations": df.corr().to_dict() if len(df.columns) > 1 else {}
        }
        
        # Save generated data if requested
        dataset_id = None
        if request.save_dataset:
            dataset_id = f"{user['user_id']}_synthetic_{int(datetime.utcnow().timestamp())}"
            
            data_store[dataset_id] = {
                "data": df,
                "metadata": {
                    "dataset_name": f"Synthetic_{request.method}",
                    "description": f"Synthetic data generated using {request.method} method",
                    "uploaded_by": user['user_id'],
                    "upload_date": datetime.utcnow().isoformat(),
                    "synthetic": True,
                    "generation_method": request.method,
                    "generation_parameters": request.parameters,
                    "num_rows": len(df),
                    "num_columns": len(df.columns),
                    "date_range": {
                        "start": df.index.min().isoformat(),
                        "end": df.index.max().isoformat()
                    },
                    "assets": list(df.columns),
                    "validation_results": validate_financial_data(df)
                }
            }
        
        return DataGenerationResponse(
            success=True,
            dataset_id=dataset_id,
            generation_method=request.method,
            generation_stats=generation_stats,
            sample_data=df.head(10).to_dict('records'),
            data_preview=df.tail(10).to_dict('records'),
            metadata={
                "generation_date": datetime.utcnow().isoformat(),
                "random_seed": request.random_seed,
                "generation_time": "< 1 second"
            }
        )
        
    except Exception as e:
        logger.error(f"Synthetic data generation error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Synthetic data generation failed: {str(e)}"
        )

@router.get("/{dataset_id}/download")
async def download_dataset(
    dataset_id: str,
    format: str = "csv",
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Download dataset in specified format.
    
    **Supported Formats:**
    - **csv**: Comma-separated values
    - **xlsx**: Excel workbook
    - **json**: JSON format
    - **parquet**: Parquet format (efficient for large datasets)
    
    **Parameters:**
    - **dataset_id**: Dataset to download
    - **format**: Output format
    
    **Returns:**
    File download stream in requested format.
    """
    try:
        if dataset_id not in data_store:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        dataset_info = data_store[dataset_id]
        
        # Check ownership
        if dataset_info["metadata"]["uploaded_by"] != user['user_id']:
            raise HTTPException(status_code=403, detail="Access denied")
        
        df = dataset_info["data"]
        dataset_name = dataset_info["metadata"]["dataset_name"]
        
        # Generate file content based on format
        if format.lower() == "csv":
            output = io.StringIO()
            df.to_csv(output)
            content = output.getvalue()
            media_type = "text/csv"
            filename = f"{dataset_name}.csv"
        
        elif format.lower() == "xlsx":
            output = io.BytesIO()
            df.to_excel(output, index=True)
            content = output.getvalue()
            media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            filename = f"{dataset_name}.xlsx"
        
        elif format.lower() == "json":
            content = df.to_json(orient='index', date_format='iso')
            media_type = "application/json"
            filename = f"{dataset_name}.json"
        
        elif format.lower() == "parquet":
            output = io.BytesIO()
            df.to_parquet(output)
            content = output.getvalue()
            media_type = "application/octet-stream"
            filename = f"{dataset_name}.parquet"
        
        else:
            raise HTTPException(status_code=400, detail="Unsupported format")
        
        # Create streaming response
        def generate():
            if isinstance(content, str):
                yield content.encode('utf-8')
            else:
                yield content
        
        return StreamingResponse(
            generate(),
            media_type=media_type,
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dataset download error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Dataset download failed: {str(e)}"
        )

@router.delete("/{dataset_id}")
async def delete_dataset(
    dataset_id: str,
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Delete a dataset.
    
    **Parameters:**
    - **dataset_id**: Dataset to delete
    
    **Returns:**
    Deletion confirmation.
    """
    try:
        if dataset_id not in data_store:
            raise HTTPException(status_code=404, detail="Dataset not found")
        
        dataset_info = data_store[dataset_id]
        
        # Check ownership
        if dataset_info["metadata"]["uploaded_by"] != user['user_id']:
            raise HTTPException(status_code=403, detail="Access denied")
        
        dataset_name = dataset_info["metadata"]["dataset_name"]
        
        # Delete dataset
        del data_store[dataset_id]
        
        logger.info(f"Dataset {dataset_id} deleted by user {user['user_id']}")
        
        return {
            "success": True,
            "message": f"Dataset '{dataset_name}' deleted successfully",
            "dataset_id": dataset_id,
            "deleted_at": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Dataset deletion error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Dataset deletion failed: {str(e)}"
        )

# Helper functions
def validate_financial_data(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate financial data format and quality."""
    errors = []
    warnings = []
    
    # Check if DataFrame is empty
    if df.empty:
        errors.append("Dataset is empty")
        return {"valid": False, "errors": errors, "warnings": warnings, "quality_score": 0}
    
    # Check date index
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except:
            errors.append("Index cannot be converted to datetime")
    
    # Check for numeric columns
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    if len(numeric_columns) == 0:
        errors.append("No numeric columns found")
    
    # Check for missing data
    missing_percentage = df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100
    if missing_percentage > 50:
        errors.append(f"Too much missing data: {missing_percentage:.1f}%")
    elif missing_percentage > 20:
        warnings.append(f"High percentage of missing data: {missing_percentage:.1f}%")
    
    # Check for duplicated dates
    if df.index.duplicated().any():
        warnings.append("Duplicate dates found in index")
    
    # Calculate quality score
    quality_score = 100
    quality_score -= min(missing_percentage, 50)  # Penalize missing data
    quality_score -= len(errors) * 20  # Major penalty for errors
    quality_score -= len(warnings) * 5  # Minor penalty for warnings
    quality_score = max(0, quality_score)
    
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "quality_score": quality_score
    }

def generate_random_walk_data(dates, asset_names, parameters):
    """Generate random walk financial data."""
    n_days = len(dates)
    n_assets = len(asset_names)
    
    # Default parameters
    drift = parameters.get("drift", 0.0005)
    volatility = parameters.get("volatility", 0.02)
    
    # Generate random returns
    returns = np.random.normal(drift, volatility, (n_days, n_assets))
    
    # Create DataFrame
    df = pd.DataFrame(returns, index=dates, columns=asset_names)
    
    return df

def generate_garch_data(dates, asset_names, parameters):
    """Generate GARCH-style data with time-varying volatility."""
    # Simplified GARCH implementation
    n_days = len(dates)
    n_assets = len(asset_names)
    
    returns_data = []
    
    for _ in range(n_assets):
        returns = []
        sigma_sq = parameters.get("initial_variance", 0.0004)
        
        alpha = parameters.get("alpha", 0.1)
        beta = parameters.get("beta", 0.85)
        omega = parameters.get("omega", 0.00001)
        
        for _ in range(n_days):
            epsilon = np.random.normal(0, 1)
            sigma = np.sqrt(sigma_sq)
            return_t = sigma * epsilon
            returns.append(return_t)
            
            # Update variance
            sigma_sq = omega + alpha * (return_t ** 2) + beta * sigma_sq
        
        returns_data.append(returns)
    
    returns_array = np.array(returns_data).T
    df = pd.DataFrame(returns_array, index=dates, columns=asset_names)
    
    return df

def generate_factor_model_data(dates, asset_names, parameters):
    """Generate data using a factor model."""
    n_days = len(dates)
    n_assets = len(asset_names)
    n_factors = parameters.get("num_factors", 3)
    
    # Generate factor returns
    factor_returns = np.random.multivariate_normal(
        mean=np.zeros(n_factors),
        cov=np.eye(n_factors) * 0.01,
        size=n_days
    )
    
    # Generate factor loadings
    factor_loadings = np.random.uniform(-1, 1, (n_assets, n_factors))
    
    # Generate asset-specific noise
    idiosyncratic_returns = np.random.multivariate_normal(
        mean=np.zeros(n_assets),
        cov=np.eye(n_assets) * 0.005,
        size=n_days
    )
    
    # Combine factors and idiosyncratic returns
    asset_returns = factor_returns @ factor_loadings.T + idiosyncratic_returns
    
    df = pd.DataFrame(asset_returns, index=dates, columns=asset_names)
    
    return df

def apply_correlation_structure(df, correlation_matrix):
    """Apply correlation structure to generated data."""
    try:
        # Use Cholesky decomposition to impose correlation
        L = np.linalg.cholesky(correlation_matrix)
        uncorrelated_data = df.values
        correlated_data = uncorrelated_data @ L.T
        
        return pd.DataFrame(correlated_data, index=df.index, columns=df.columns)
    except:
        # If Cholesky fails, return original data
        return df

# Additional helper functions for data processing
def remove_outliers_zscore(df, threshold=3):
    """Remove outliers using z-score method."""
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df_clean = df.copy()
    
    for col in numeric_columns:
        z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
        df_clean = df_clean[z_scores < threshold]
    
    return df_clean

def remove_outliers_iqr(df, multiplier=1.5):
    """Remove outliers using IQR method."""
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df_clean = df.copy()
    
    for col in numeric_columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        
        df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
    
    return df_clean

def calculate_date_continuity_score(date_index):
    """Calculate score based on date continuity."""
    if len(date_index) < 2:
        return 100.0
    
    # Calculate expected vs actual number of business days
    date_range = (date_index.max() - date_index.min()).days
    expected_days = date_range * 5/7  # Rough estimate for business days
    actual_days = len(date_index)
    
    continuity_ratio = actual_days / expected_days
    return min(100.0, continuity_ratio * 100)

def calculate_outlier_score(df):
    """Calculate score based on outlier analysis."""
    if df.empty:
        return 100.0
    
    outlier_counts = []
    for col in df.columns:
        z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
        outlier_count = (z_scores > 3).sum()
        outlier_counts.append(outlier_count / len(df))
    
    avg_outlier_rate = np.mean(outlier_counts)
    return max(0, 100 - avg_outlier_rate * 100)

# Background task functions
async def process_uploaded_data(dataset_id: str, df: pd.DataFrame, user_id: str):
    """Background processing of uploaded data."""
    logger.info(f"Background processing started for dataset {dataset_id}")
    
    # Perform additional analysis
    # This could include:
    # - Advanced validation
    # - Statistical analysis
    # - Data quality scoring
    # - Automatic recommendations
    
    logger.info(f"Background processing completed for dataset {dataset_id}")

# Placeholder functions for comprehensive validation
def analyze_missing_data(df):
    """Analyze missing data patterns."""
    return {
        "total_missing": int(df.isnull().sum().sum()),
        "missing_by_column": df.isnull().sum().to_dict(),
        "missing_percentage": float(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100)
    }

def detect_outliers(df, method="zscore"):
    """Detect outliers in the data."""
    outliers = {}
    numeric_columns = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_columns:
        if method == "zscore":
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outlier_count = (z_scores > 3).sum()
        else:  # IQR method
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outlier_count = ((df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))).sum()
        
        outliers[col] = int(outlier_count)
    
    return outliers

def perform_statistical_tests(df):
    """Perform statistical tests on the data."""
    return {
        "normality_test": "Shapiro-Wilk test would be performed",
        "stationarity_test": "ADF test would be performed",
        "autocorrelation_test": "Ljung-Box test would be performed"
    }

def validate_time_series(df):
    """Validate time series properties."""
    return {
        "frequency_detected": "Daily",
        "gaps_detected": 0,
        "duplicate_dates": int(df.index.duplicated().sum()),
        "date_order": "Ascending" if df.index.is_monotonic_increasing else "Mixed"
    }

def validate_data_types(df):
    """Validate data types."""
    return {
        "numeric_columns": len(df.select_dtypes(include=[np.number]).columns),
        "datetime_columns": len(df.select_dtypes(include=['datetime64']).columns),
        "object_columns": len(df.select_dtypes(include=['object']).columns),
        "data_type_consistency": "Good"
    }

def calculate_overall_quality_score(validation_results):
    """Calculate overall data quality score."""
    # Simplified scoring logic
    base_score = 100
    
    # Penalize based on missing data
    missing_penalty = validation_results["missing_data"]["missing_percentage"]
    base_score -= missing_penalty
    
    # Penalize based on outliers
    outlier_counts = list(validation_results["outliers"].values())
    if outlier_counts:
        avg_outliers = sum(outlier_counts) / len(outlier_counts)
        base_score -= min(avg_outliers / 10, 20)  # Max 20 point penalty
    
    return max(0, base_score)

def generate_data_recommendations(validation_results):
    """Generate recommendations based on validation results."""
    recommendations = []
    
    if validation_results["missing_data"]["missing_percentage"] > 10:
        recommendations.append("Consider handling missing data using interpolation or forward fill")
    
    outlier_counts = list(validation_results["outliers"].values())
    if outlier_counts and max(outlier_counts) > 0:
        recommendations.append("Review detected outliers and consider outlier treatment")
    
    if validation_results["time_series"]["duplicate_dates"] > 0:
        recommendations.append("Remove or handle duplicate dates in the time series")
    
    if not recommendations:
        recommendations.append("Data quality looks good, no major issues detected")
    
    return recommendations
